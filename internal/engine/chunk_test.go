package engine

import (
	"os"
	"path/filepath"
	"testing"
)

type fakeEngine struct {
	maxBucket int
	calls     int
	texts     []string
}

func (f *fakeEngine) Kind() Kind            { return KindParakeet }
func (f *fakeEngine) ModelName() string     { return "fake-parakeet" }
func (f *fakeEngine) SampleRate() int       { return 16000 }
func (f *fakeEngine) MaxBucketSamples() int { return f.maxBucket }
func (f *fakeEngine) Close() error          { return nil }
func (f *fakeEngine) TranscribeBucket(samples []float32, _ Request) (Result, error) {
	idx := f.calls
	f.calls++
	txt := ""
	if idx < len(f.texts) {
		txt = f.texts[idx]
	}
	return Result{
		Text:           txt,
		Kind:           KindParakeet,
		ModelName:      "fake-parakeet",
		ResidencyMode:  "resident",
		AudioDurationS: float64(len(samples)) / 16000.0,
		TotalMS:        12.5,
		Chunks:         1,
	}, nil
}

func TestSplitLongAudioFindsSilenceBoundary(t *testing.T) {
	const sr = 16000
	const maxBucket = 4 * sr // 4 seconds

	// 6 seconds of loud tone, except a 0.4s quiet pause centered at 3.5s
	// (inside the final 25% search window [3.0s, 4.0s]).
	samples := make([]float32, 6*sr)
	for i := range samples {
		samples[i] = 0.5
	}
	pauseStart := int(3.3 * sr)
	pauseEnd := int(3.7 * sr)
	for i := pauseStart; i < pauseEnd; i++ {
		samples[i] = 0.0
	}

	chunks := SplitLongAudio(samples, sr, maxBucket)
	if len(chunks) != 2 {
		t.Fatalf("got %d chunks, want 2", len(chunks))
	}
	firstLen := len(chunks[0])
	if firstLen < pauseStart || firstLen > pauseEnd {
		t.Fatalf("split point %d not inside silence window [%d, %d]", firstLen, pauseStart, pauseEnd)
	}
	if len(chunks[0])+len(chunks[1]) != len(samples) {
		t.Fatalf("total sample count mismatch: %d + %d != %d", len(chunks[0]), len(chunks[1]), len(samples))
	}
}

func TestTranscribeSkipsShortTapAndStitchesLongAudio(t *testing.T) {
	fe := &fakeEngine{maxBucket: 16000 * 2, texts: []string{"Hello world.", "How are you?"}}

	// Sub-100ms tap should not invoke engine.
	res, err := Transcribe(fe, make([]float32, 800), Request{})
	if err != nil {
		t.Fatalf("short tap: %v", err)
	}
	if res.Text != "" || fe.calls != 0 {
		t.Fatalf("expected empty result and 0 calls on short tap, got %+v (calls=%d)", res, fe.calls)
	}

	// 3.5s audio with 2s bucket -> 2 chunks stitched with space.
	res, err = Transcribe(fe, make([]float32, 16000*3+8000), Request{})
	if err != nil {
		t.Fatalf("long transcribe: %v", err)
	}
	if res.Text != "Hello world. How are you?" || res.Chunks != 2 || fe.calls != 2 {
		t.Fatalf("unexpected stitched result: %+v (calls=%d)", res, fe.calls)
	}
}

func TestDetectKind(t *testing.T) {
	dir := t.TempDir()

	pDir := filepath.Join(dir, "parakeet")
	_ = os.MkdirAll(pDir, 0o755)
	_ = os.WriteFile(filepath.Join(pDir, "manifest.json"), []byte(`{"pred_step":{},"durations":[0,1]}`), 0o644)
	if got, err := DetectKind(pDir); err != nil || got != KindParakeet {
		t.Fatalf("DetectKind(parakeet) = (%q, %v)", got, err)
	}

	wDir := filepath.Join(dir, "whisper")
	_ = os.MkdirAll(wDir, 0o755)
	_ = os.WriteFile(filepath.Join(wDir, "whisper.json"), []byte(`{}`), 0o644)
	if got, err := DetectKind(wDir); err != nil || got != KindWhisper {
		t.Fatalf("DetectKind(whisper) = (%q, %v)", got, err)
	}

	mDir := filepath.Join(dir, "moonshine")
	_ = os.MkdirAll(mDir, 0o755)
	_ = os.WriteFile(filepath.Join(mDir, "manifest.json"), []byte(`{"cross_kv":{},"max_samples":160000}`), 0o644)
	if got, err := DetectKind(mDir); err != nil || got != KindMoonshine {
		t.Fatalf("DetectKind(moonshine) = (%q, %v)", got, err)
	}
}
