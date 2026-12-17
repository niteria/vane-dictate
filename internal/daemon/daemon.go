package daemon

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/niteria/vane-dictate/internal/audio"
	"github.com/niteria/vane-dictate/internal/engine"
	"github.com/niteria/vane-dictate/internal/inject"
)

// Config configures a Daemon instance.
type Config struct {
	SocketPath  string
	StatePath   string
	HTTPAddr    string
	APIKey      string
	DefaultLang string
	DefaultTask string
	Preload     bool
	IdleUnload  time.Duration // 0 disables idle auto-unload
	PauseMedia  bool
	Loader      engine.Loader
	Recorder    audio.Recorder
	Injector    inject.Injector
	Logger      *log.Logger
}

// Daemon coordinates microphone recording, lazy/warm ANE model lifecycle,
// Wayland text injection, Waybar state broadcasts, and optional HTTP transcription.
type Daemon struct {
	cfg Config
	log *log.Logger

	mu           sync.Mutex
	phase        Phase
	lastErr      string
	recSess      audio.Session
	mediaPauser  audio.MediaPauser
	transcribing bool
	subscribers  map[chan StateSnapshot]struct{}
	idleTimer    *time.Timer
	idleGen      uint64
	closed       bool

	// Engine lifecycle (protected by engMu; transcribeMu serializes ANE execution).
	engMu        sync.Mutex
	transcribeMu sync.Mutex
	eng          engine.Engine
	modelName    string
	modelKind    string
	residency    string
	loading      bool
	loadDone     chan struct{}
	loadErr      error
}

// New constructs a Daemon from cfg.
func New(cfg Config) (*Daemon, error) {
	if cfg.Loader == nil {
		return nil, errors.New("daemon requires engine.Loader")
	}
	if cfg.Recorder == nil {
		cfg.Recorder = audio.PipeWireRecorder{}
	}
	if cfg.Injector == nil {
		cfg.Injector = inject.WaylandInjector{Mode: inject.ModeUniversal, PreserveClip: true}
	}
	if cfg.SocketPath == "" {
		cfg.SocketPath = DefaultSocketPath()
	}
	if cfg.StatePath == "" {
		cfg.StatePath = DefaultStatePath()
	}
	logger := cfg.Logger
	if logger == nil {
		logger = log.New(os.Stderr, "vane-dictate: ", log.LstdFlags)
	}
	return &Daemon{
		cfg:         cfg,
		log:         logger,
		phase:       PhaseIdle,
		mediaPauser: audio.MediaPauser{Enabled: cfg.PauseMedia},
		subscribers: make(map[chan StateSnapshot]struct{}),
	}, nil
}

// State returns a snapshot of the daemon's current state.
func (d *Daemon) State() StateSnapshot {
	d.mu.Lock()
	phase := d.phase
	lastErr := d.lastErr
	d.mu.Unlock()

	d.engMu.Lock()
	loaded := d.eng != nil
	loading := d.loading
	name := d.modelName
	kind := d.modelKind
	residency := d.residency
	d.engMu.Unlock()

	return StateSnapshot{
		Phase:         phase,
		ModelLoaded:   loaded,
		ModelLoading:  loading,
		ModelName:     name,
		ModelKind:     kind,
		ResidencyMode: residency,
		LastError:     lastErr,
	}
}

func (d *Daemon) broadcast() {
	snap := d.State()
	d.writeStateFile(snap)

	d.mu.Lock()
	for ch := range d.subscribers {
		select {
		case ch <- snap:
		default:
			// Drop oldest unread snapshot so a slow subscriber never blocks the daemon.
			select {
			case <-ch:
			default:
			}
			select {
			case ch <- snap:
			default:
			}
		}
	}
	d.mu.Unlock()
}

func (d *Daemon) writeStateFile(snap StateSnapshot) {
	if d.cfg.StatePath == "" {
		return
	}
	dir := filepath.Dir(d.cfg.StatePath)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return
	}
	raw, err := json.Marshal(snap)
	if err != nil {
		return
	}
	raw = append(raw, '\n')
	tmp := d.cfg.StatePath + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o600); err == nil {
		_ = os.Rename(tmp, d.cfg.StatePath)
	}
}

func (d *Daemon) subscribe() (chan StateSnapshot, func()) {
	ch := make(chan StateSnapshot, 8)
	d.mu.Lock()
	d.subscribers[ch] = struct{}{}
	d.mu.Unlock()
	ch <- d.State()
	return ch, func() {
		d.mu.Lock()
		delete(d.subscribers, ch)
		d.mu.Unlock()
	}
}

// startWarmup begins loading the ANE engine in the background if it is not yet
// loaded or currently loading. Safe to call concurrently.
func (d *Daemon) startWarmup() {
	d.engMu.Lock()
	if d.eng != nil || d.loading {
		d.engMu.Unlock()
		return
	}
	d.loading = true
	d.loadErr = nil
	done := make(chan struct{})
	d.loadDone = done
	d.engMu.Unlock()

	d.broadcast()

	go func() {
		t0 := time.Now()
		eng, err := d.cfg.Loader()
		d.engMu.Lock()
		d.loading = false
		if err != nil {
			d.loadErr = err
		} else {
			d.eng = eng
			d.modelName = eng.ModelName()
			d.modelKind = string(eng.Kind())
			d.log.Printf("loaded ANE model %s (%s) in %s", d.modelName, d.modelKind, time.Since(t0).Round(time.Millisecond))
		}
		close(done)
		d.engMu.Unlock()

		d.broadcast()
		if err == nil {
			d.resetIdleTimer()
		}
	}()
}

// ensureEngine waits for any in-flight warmup (or triggers one) and returns the loaded Engine.
func (d *Daemon) ensureEngine() (engine.Engine, error) {
	d.engMu.Lock()
	if d.eng != nil {
		eng := d.eng
		d.engMu.Unlock()
		return eng, nil
	}
	if !d.loading {
		d.engMu.Unlock()
		d.startWarmup()
		d.engMu.Lock()
	}
	done := d.loadDone
	d.engMu.Unlock()

	if done != nil {
		<-done
	}

	d.engMu.Lock()
	defer d.engMu.Unlock()
	if d.eng != nil {
		return d.eng, nil
	}
	if d.loadErr != nil {
		return nil, d.loadErr
	}
	return nil, errors.New("ANE engine failed to load")
}

// Unload closes the resident ANE engine (releasing all /dev/accel/accel0 FDs
// and pinned DMA surfaces). Safe to call on idle timeout or before deep sleep.
func (d *Daemon) Unload() error {
	// Wait for any in-flight transcription to finish so we never close under ANE execution.
	d.transcribeMu.Lock()
	defer d.transcribeMu.Unlock()

	// Also wait for any in-flight load to finish cleanly before closing.
	d.engMu.Lock()
	done := d.loadDone
	loading := d.loading
	d.engMu.Unlock()
	if loading && done != nil {
		<-done
	}

	d.mu.Lock()
	if d.idleTimer != nil {
		d.idleTimer.Stop()
		d.idleTimer = nil
	}
	// Do not unload if a recording is actively in progress.
	if d.phase == PhaseRecording {
		d.mu.Unlock()
		return nil
	}
	d.mu.Unlock()

	d.engMu.Lock()
	eng := d.eng
	d.eng = nil
	d.residency = ""
	d.engMu.Unlock()

	if eng == nil {
		return nil
	}
	err := eng.Close()
	d.log.Printf("unloaded ANE model (released device memory)")
	d.broadcast()
	return err
}

func (d *Daemon) resetIdleTimer() {
	if d.cfg.IdleUnload <= 0 {
		return
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return
	}
	if d.idleTimer != nil {
		d.idleTimer.Stop()
	}
	d.idleGen++
	gen := d.idleGen
	d.idleTimer = time.AfterFunc(d.cfg.IdleUnload, func() {
		d.mu.Lock()
		if d.closed || d.idleGen != gen || d.phase != PhaseIdle || d.transcribing {
			d.mu.Unlock()
			return
		}
		d.mu.Unlock()
		_ = d.Unload()
	})
}

// Start begins microphone capture and warms the ANE model concurrently in the background.
func (d *Daemon) Start(ctx context.Context) (RPCResponse, error) {
	d.mu.Lock()
	if d.phase == PhaseRecording {
		d.mu.Unlock()
		return RPCResponse{OK: true, Action: "start", State: d.State()}, nil
	}
	if d.phase == PhaseTranscribing {
		d.mu.Unlock()
		return RPCResponse{OK: false, Action: "start", Error: "transcription in progress", State: d.State()}, errors.New("transcription in progress")
	}
	if d.idleTimer != nil {
		d.idleTimer.Stop()
	}
	d.mediaPauser.Pause()
	sess, err := d.cfg.Recorder.Start(ctx)
	if err != nil {
		d.mediaPauser.Resume()
		d.phase = PhaseError
		d.lastErr = err.Error()
		d.mu.Unlock()
		d.broadcast()
		return RPCResponse{OK: false, Action: "start", Error: err.Error(), State: d.State()}, err
	}
	d.recSess = sess
	d.phase = PhaseRecording
	d.lastErr = ""
	d.mu.Unlock()

	// Warm ANE chains concurrently while the user speaks!
	d.startWarmup()
	d.broadcast()
	return RPCResponse{OK: true, Action: "start", State: d.State()}, nil
}

// Stop ends recording, runs ANE transcription, and optionally injects the text.
func (d *Daemon) Stop(req RPCRequest) (RPCResponse, error) {
	d.mu.Lock()
	if d.phase != PhaseRecording || d.recSess == nil {
		d.mu.Unlock()
		return RPCResponse{OK: true, Action: "stop", NoSpeech: true, State: d.State()}, nil
	}
	sess := d.recSess
	d.recSess = nil
	d.phase = PhaseTranscribing
	d.transcribing = true
	d.mu.Unlock()

	d.broadcast()

	samples, stopErr := sess.Stop()
	d.mediaPauser.Resume()
	if stopErr != nil {
		d.finishWithError(stopErr)
		return RPCResponse{OK: false, Action: "stop", Error: stopErr.Error(), State: d.State()}, stopErr
	}

	lang := req.Language
	if lang == "" {
		lang = d.cfg.DefaultLang
	}
	res, err := d.TranscribeSamples(samples, engine.Request{
		Language: lang,
		Task:     d.cfg.DefaultTask,
	})
	if err != nil {
		d.finishWithError(err)
		return RPCResponse{OK: false, Action: "stop", Error: err.Error(), State: d.State()}, err
	}

	text := strings.TrimSpace(res.Text)
	if text != "" && !req.PrintOnly {
		if injErr := d.cfg.Injector.Inject(text); injErr != nil {
			d.log.Printf("inject error: %v", injErr)
		}
	}

	d.mu.Lock()
	d.phase = PhaseIdle
	d.lastErr = ""
	d.transcribing = false
	d.mu.Unlock()

	d.broadcast()
	d.resetIdleTimer()

	return RPCResponse{
		OK:        true,
		Action:    "stop",
		Text:      text,
		NoSpeech:  text == "",
		TotalMS:   res.TotalMS,
		AudioSecs: res.AudioDurationS,
		State:     d.State(),
	}, nil
}

// Cancel aborts an active recording without transcribing.
func (d *Daemon) Cancel() RPCResponse {
	d.mu.Lock()
	sess := d.recSess
	d.recSess = nil
	if d.phase == PhaseRecording {
		d.phase = PhaseIdle
	}
	d.mu.Unlock()

	if sess != nil {
		_ = sess.Cancel()
		d.mediaPauser.Resume()
		d.broadcast()
		d.resetIdleTimer()
	}
	return RPCResponse{OK: true, Action: "cancel", State: d.State()}
}

// Toggle starts recording if idle, or stops and transcribes if recording.
func (d *Daemon) Toggle(ctx context.Context, req RPCRequest) (RPCResponse, error) {
	d.mu.Lock()
	isRec := d.phase == PhaseRecording
	d.mu.Unlock()
	if isRec {
		return d.Stop(req)
	}
	return d.Start(ctx)
}

// TranscribeSamples runs 16 kHz mono float32 samples through the daemon's managed
// ANE engine (serialized across dictation and HTTP requests).
func (d *Daemon) TranscribeSamples(samples []float32, req engine.Request) (engine.Result, error) {
	d.transcribeMu.Lock()
	defer d.transcribeMu.Unlock()

	eng, err := d.ensureEngine()
	if err != nil {
		return engine.Result{}, err
	}
	res, err := engine.Transcribe(eng, samples, req)
	if err != nil {
		return engine.Result{}, err
	}
	if res.ResidencyMode != "" {
		d.engMu.Lock()
		d.residency = res.ResidencyMode
		d.engMu.Unlock()
	}
	d.resetIdleTimer()
	return res, nil
}

func (d *Daemon) finishWithError(err error) {
	d.mu.Lock()
	d.phase = PhaseError
	d.lastErr = err.Error()
	d.transcribing = false
	d.mu.Unlock()
	d.broadcast()
	d.resetIdleTimer()
}

// Serve runs the Unix control socket server (and optional HTTP server) until ctx
// is cancelled, cleanly releasing ANE resources on exit.
func (d *Daemon) Serve(ctx context.Context) error {
	sockDir := filepath.Dir(d.cfg.SocketPath)
	if err := os.MkdirAll(sockDir, 0o700); err != nil {
		return fmt.Errorf("create socket dir: %w", err)
	}
	_ = os.Remove(d.cfg.SocketPath)

	ln, err := net.Listen("unix", d.cfg.SocketPath)
	if err != nil {
		return fmt.Errorf("listen unix %q: %w", d.cfg.SocketPath, err)
	}
	_ = os.Chmod(d.cfg.SocketPath, 0o600)

	defer func() {
		d.mu.Lock()
		d.closed = true
		if d.idleTimer != nil {
			d.idleTimer.Stop()
		}
		sess := d.recSess
		d.recSess = nil
		d.mu.Unlock()
		if sess != nil {
			_ = sess.Cancel()
			d.mediaPauser.Resume()
		}
		_ = d.Unload()
		_ = ln.Close()
		_ = os.Remove(d.cfg.SocketPath)
	}()

	d.broadcast()
	if d.cfg.Preload {
		d.startWarmup()
	}

	var httpErrCh chan error
	if d.cfg.HTTPAddr != "" {
		httpErrCh = make(chan error, 1)
		go func() {
			httpErrCh <- d.serveHTTP(ctx)
		}()
	}

	go func() {
		<-ctx.Done()
		_ = ln.Close()
	}()

	for {
		conn, err := ln.Accept()
		if err != nil {
			if ctx.Err() != nil {
				if httpErrCh != nil {
					<-httpErrCh
				}
				return nil
			}
			return fmt.Errorf("accept unix socket: %w", err)
		}
		go d.handleConn(ctx, conn)
	}
}

func (d *Daemon) handleConn(ctx context.Context, conn net.Conn) {
	defer conn.Close()
	sc := bufio.NewScanner(conn)
	sc.Buffer(make([]byte, 4096), 64*1024)
	if !sc.Scan() {
		return
	}
	var req RPCRequest
	if err := json.Unmarshal(sc.Bytes(), &req); err != nil {
		_ = writeJSONLine(conn, RPCResponse{OK: false, Error: fmt.Sprintf("invalid json: %v", err), State: d.State()})
		return
	}

	switch req.Action {
	case "start":
		resp, _ := d.Start(ctx)
		_ = writeJSONLine(conn, resp)
	case "stop":
		resp, _ := d.Stop(req)
		_ = writeJSONLine(conn, resp)
	case "toggle":
		resp, _ := d.Toggle(ctx, req)
		_ = writeJSONLine(conn, resp)
	case "cancel":
		_ = writeJSONLine(conn, d.Cancel())
	case "status":
		_ = writeJSONLine(conn, RPCResponse{OK: true, Action: "status", State: d.State()})
	case "unload":
		err := d.Unload()
		resp := RPCResponse{OK: err == nil, Action: "unload", State: d.State()}
		if err != nil {
			resp.Error = err.Error()
		}
		_ = writeJSONLine(conn, resp)
	case "watch":
		d.handleWatch(ctx, conn, req.Waybar)
	default:
		_ = writeJSONLine(conn, RPCResponse{OK: false, Error: fmt.Sprintf("unknown action %q", req.Action), State: d.State()})
	}
}

func (d *Daemon) handleWatch(ctx context.Context, conn net.Conn, waybar bool) {
	ch, unsub := d.subscribe()
	defer unsub()

	for {
		select {
		case <-ctx.Done():
			return
		case snap := <-ch:
			var err error
			if waybar {
				err = writeJSONLine(conn, snap.ToWaybar())
			} else {
				err = writeJSONLine(conn, snap)
			}
			if err != nil {
				return
			}
		}
	}
}

func writeJSONLine(conn net.Conn, v any) error {
	raw, err := json.Marshal(v)
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	_, err = conn.Write(raw)
	return err
}
