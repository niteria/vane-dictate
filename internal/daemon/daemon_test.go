package daemon

import (
	"bufio"
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"io"
	"log"
	"mime/multipart"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/niteria/vane-dictate/internal/audio"
	"github.com/niteria/vane-dictate/internal/engine"
)

type mockEngine struct {
	mu        sync.Mutex
	closed    bool
	text      string
	modelName string
	onClose   func()
}

func (m *mockEngine) Kind() engine.Kind { return engine.KindParakeet }
func (m *mockEngine) ModelName() string {
	if m.modelName != "" {
		return m.modelName
	}
	return "parakeet-tdt-0.6b-v3"
}
func (m *mockEngine) SampleRate() int       { return 16000 }
func (m *mockEngine) MaxBucketSamples() int { return 16000 * 20 }
func (m *mockEngine) TranscribeBucket(samples []float32, _ engine.Request) (engine.Result, error) {
	return engine.Result{
		Text:           m.text,
		Kind:           engine.KindParakeet,
		ModelName:      "parakeet-tdt-0.6b-v3",
		ResidencyMode:  "resident",
		AudioDurationS: float64(len(samples)) / 16000.0,
		TotalMS:        42.0,
		Chunks:         1,
	}, nil
}
func (m *mockEngine) Close() error {
	m.mu.Lock()
	already := m.closed
	m.closed = true
	m.mu.Unlock()
	if !already && m.onClose != nil {
		m.onClose()
	}
	return nil
}

type mockRecorder struct {
	samples []float32
}

func (r *mockRecorder) Start(_ context.Context) (audio.Session, error) {
	return &mockSession{samples: r.samples}, nil
}

type mockSession struct {
	samples []float32
}

func (s *mockSession) Metrics() (int, float32, time.Duration) {
	return len(s.samples), 0.65, 500 * time.Millisecond
}
func (s *mockSession) Snapshot() []float32      { return append([]float32(nil), s.samples...) }
func (s *mockSession) Stop() ([]float32, error) { return s.samples, nil }
func (s *mockSession) Cancel() error            { return nil }

type mockInjector struct {
	mu    sync.Mutex
	texts []string
}

func (i *mockInjector) Inject(text string) error {
	i.mu.Lock()
	i.texts = append(i.texts, text)
	i.mu.Unlock()
	return nil
}

func makeTestWAV(samples []int16) []byte {
	var b bytes.Buffer
	dataSize := uint32(len(samples) * 2)
	b.WriteString("RIFF")
	_ = binary.Write(&b, binary.LittleEndian, uint32(36+dataSize))
	b.WriteString("WAVEfmt ")
	_ = binary.Write(&b, binary.LittleEndian, uint32(16))
	_ = binary.Write(&b, binary.LittleEndian, uint16(1))
	_ = binary.Write(&b, binary.LittleEndian, uint16(1))
	_ = binary.Write(&b, binary.LittleEndian, uint32(16000))
	_ = binary.Write(&b, binary.LittleEndian, uint32(32000))
	_ = binary.Write(&b, binary.LittleEndian, uint16(2))
	_ = binary.Write(&b, binary.LittleEndian, uint16(16))
	b.WriteString("data")
	_ = binary.Write(&b, binary.LittleEndian, dataSize)
	for _, s := range samples {
		_ = binary.Write(&b, binary.LittleEndian, s)
	}
	return b.Bytes()
}

func TestDaemonToggleIdleUnloadAndWatch(t *testing.T) {
	// Keep the AF_UNIX socket path well below Linux's 108-byte sun_path limit.
	dir, err := os.MkdirTemp("/tmp", "vd-*")
	if err != nil {
		t.Fatalf("MkdirTemp: %v", err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })
	sock := filepath.Join(dir, "c.sock")
	statePath := filepath.Join(dir, "state.json")

	var loads, closes atomic.Int32
	inj := &mockInjector{}

	speech := make([]float32, 16000)
	for i := range speech {
		speech[i] = 0.1
	}

	d, err := New(Config{
		SocketPath:      sock,
		StatePath:       statePath,
		IdleUnload:      120 * time.Millisecond,
		LivePreview:     true,
		PreviewInterval: 20 * time.Millisecond,
		LevelInterval:   15 * time.Millisecond,
		Logger:          log.New(io.Discard, "", 0),
		Recorder:        &mockRecorder{samples: speech},
		Injector:        inj,
		Loader: func() (engine.Engine, error) {
			loads.Add(1)
			time.Sleep(15 * time.Millisecond)
			return &mockEngine{
				text:    "Cześć świat",
				onClose: func() { closes.Add(1) },
			}, nil
		},
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	errCh := make(chan error, 1)
	go func() { errCh <- d.Serve(ctx) }()

	// Wait for socket.
	for i := 0; i < 50; i++ {
		if _, err := Send(sock, RPCRequest{Action: "status"}); err == nil {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}

	// Open a watch subscriber.
	wConn, err := net.Dial("unix", sock)
	if err != nil {
		t.Fatalf("dial watch: %v", err)
	}
	defer wConn.Close()
	if err := writeJSONLine(wConn, RPCRequest{Action: "watch", Waybar: true}); err != nil {
		t.Fatalf("send watch: %v", err)
	}
	wScan := bufio.NewScanner(wConn)
	if !wScan.Scan() {
		t.Fatal("expected initial watch message")
	}

	// Toggle -> starts recording & warms ANE in parallel.
	resp, err := Send(sock, RPCRequest{Action: "toggle"})
	if err != nil || !resp.OK || resp.State.Phase != PhaseRecording {
		t.Fatalf("toggle start = (%+v, %v)", resp, err)
	}

	// Wait briefly for live preview loop to populate partial_text + audio_level.
	previewDeadline := time.Now().Add(1 * time.Second)
	gotPartial := false
	for time.Now().Before(previewDeadline) {
		st, err := Send(sock, RPCRequest{Action: "status"})
		if err == nil && st.State.PartialText == "Cześć świat" && st.State.AudioLevel > 0 {
			gotPartial = true
			break
		}
		time.Sleep(15 * time.Millisecond)
	}
	if !gotPartial {
		st, _ := Send(sock, RPCRequest{Action: "status"})
		t.Fatalf("expected live preview partial_text and audio_level while recording, got %+v", st.State)
	}

	// Toggle -> stops recording, transcribes, injects Polish UTF-8 text.
	resp, err = Send(sock, RPCRequest{Action: "toggle"})
	if err != nil || !resp.OK || resp.Text != "Cześć świat" {
		t.Fatalf("toggle stop = (%+v, %v)", resp, err)
	}
	inj.mu.Lock()
	if len(inj.texts) != 1 || inj.texts[0] != "Cześć świat" {
		t.Fatalf("injected texts = %v", inj.texts)
	}
	inj.mu.Unlock()

	// Print-only stop must NOT inject.
	if _, err := Send(sock, RPCRequest{Action: "start"}); err != nil {
		t.Fatalf("start 2: %v", err)
	}
	resp, err = Send(sock, RPCRequest{Action: "stop", PrintOnly: true})
	if err != nil || !resp.OK || resp.Text != "Cześć świat" {
		t.Fatalf("stop --print = (%+v, %v)", resp, err)
	}
	inj.mu.Lock()
	if len(inj.texts) != 1 {
		t.Fatalf("PrintOnly should not inject; got %v", inj.texts)
	}
	inj.mu.Unlock()

	// Wait for idle auto-unload to release the ANE engine.
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		st, err := Send(sock, RPCRequest{Action: "status"})
		if err == nil && !st.State.ModelLoaded && closes.Load() >= 1 {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if closes.Load() < 1 {
		t.Fatalf("expected idle auto-unload to close ANE engine, closes=%d", closes.Load())
	}
	if loads.Load() != 1 {
		t.Fatalf("expected 1 model load across 2 back-to-back dictations, got %d", loads.Load())
	}

	cancel()
	if err := <-errCh; err != nil {
		t.Fatalf("Serve returned error: %v", err)
	}
}

func TestHTTPTranscriptionsAndAuth(t *testing.T) {
	d, err := New(Config{
		SocketPath: filepath.Join(t.TempDir(), "c.sock"),
		StatePath:  filepath.Join(t.TempDir(), "s.json"),
		APIKey:     "secret-key",
		Logger:     log.New(io.Discard, "", 0),
		Loader: func() (engine.Engine, error) {
			return &mockEngine{text: "hello from ane"}, nil
		},
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer d.Unload()

	srv := httptest.NewServer(d.httpHandler())
	defer srv.Close()

	// Missing auth -> 401.
	resp, err := http.Get(srv.URL + "/health")
	if err != nil {
		t.Fatalf("GET /health: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("unauthenticated /health = %d, want 401", resp.StatusCode)
	}

	// Authenticated multipart WAV upload -> OpenAI JSON response.
	var body bytes.Buffer
	mw := multipart.NewWriter(&body)
	fw, err := mw.CreateFormFile("file", "clip.wav")
	if err != nil {
		t.Fatal(err)
	}
	_, _ = fw.Write(makeTestWAV(make([]int16, 8000)))
	_ = mw.WriteField("language", "pl")
	_ = mw.Close()

	req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/audio/transcriptions", &body)
	req.Header.Set("Content-Type", mw.FormDataContentType())
	req.Header.Set("Authorization", "Bearer secret-key")

	resp, err = http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("POST /v1/audio/transcriptions: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		raw, _ := io.ReadAll(resp.Body)
		t.Fatalf("status=%d body=%s", resp.StatusCode, raw)
	}
	var parsed struct {
		Text string `json:"text"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&parsed); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if parsed.Text != "hello from ane" {
		t.Fatalf("got text %q, want %q", parsed.Text, "hello from ane")
	}
}

func TestSwitchModelLive(t *testing.T) {
	dir := t.TempDir()
	mV2 := filepath.Join(dir, "model-v2")
	mV3 := filepath.Join(dir, "model-v3")
	if err := os.MkdirAll(mV2, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(mV3, 0o755); err != nil {
		t.Fatal(err)
	}
	_ = os.WriteFile(filepath.Join(mV2, "manifest.json"), []byte(`{"model_name":"nvidia/parakeet-tdt-0.6b-v2"}`), 0o644)
	_ = os.WriteFile(filepath.Join(mV3, "manifest.json"), []byte(`{"model_name":"nvidia/parakeet-tdt-0.6b-v3"}`), 0o644)
	link := filepath.Join(dir, "model")
	if err := os.Symlink("model-v2", link); err != nil {
		t.Fatal(err)
	}

	opts := DiscoverModels(link)
	if len(opts) != 2 {
		t.Fatalf("DiscoverModels = %d, want 2: %+v", len(opts), opts)
	}

	var loadedPaths []string
	var closedCount atomic.Int32
	d, err := New(Config{
		SocketPath: filepath.Join(dir, "c.sock"),
		StatePath:  filepath.Join(dir, "s.json"),
		ModelPath:  link,
		Logger:     log.New(io.Discard, "", 0),
		LoaderForPath: func(p string) (engine.Engine, error) {
			loadedPaths = append(loadedPaths, p)
			return &mockEngine{
				text:      filepath.Base(p),
				modelName: readModelNameFromManifest(p),
				onClose:   func() { closedCount.Add(1) },
			}, nil
		},
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer d.Unload()

	if st := d.State(); st.ModelName != "nvidia/parakeet-tdt-0.6b-v2" {
		t.Fatalf("standby ModelName = %q, want v2", st.ModelName)
	}
	if _, err := d.ensureEngine(); err != nil {
		t.Fatalf("ensureEngine: %v", err)
	}

	// Cycle live from v2 -> v3.
	if err := d.SwitchModel(""); err != nil {
		t.Fatalf("SwitchModel: %v", err)
	}
	if closedCount.Load() != 1 {
		t.Fatalf("expected previous engine closed on switch, got %d", closedCount.Load())
	}
	if st := d.State(); st.ModelName != "nvidia/parakeet-tdt-0.6b-v3" {
		t.Fatalf("after switch ModelName = %q, want v3", st.ModelName)
	}
	target, err := os.Readlink(link)
	if err != nil || target != "model-v3" {
		t.Fatalf("symlink target = %q (err=%v), want model-v3", target, err)
	}
	// Wait for background reload of v3.
	if _, err := d.ensureEngine(); err != nil {
		t.Fatalf("ensureEngine after switch: %v", err)
	}
	if len(loadedPaths) != 2 || filepath.Base(loadedPaths[1]) != "model-v3" {
		t.Fatalf("unexpected loadedPaths: %v", loadedPaths)
	}
}
