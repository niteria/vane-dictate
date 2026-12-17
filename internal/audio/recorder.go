// Package audio captures 16 kHz mono microphone input on demand via PipeWire
// (keeping the audio DSP completely idle when not recording), decodes uploaded
// WAV files, and optionally pauses MPRIS media players while dictating.
package audio

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os/exec"
	"sync"
	"syscall"
	"time"
)

// Session is an active microphone recording session.
type Session interface {
	// Metrics returns the current captured sample count, smoothed audio level
	// in [0, 1], and elapsed recording duration without copying audio samples.
	Metrics() (sampleCount int, level float32, elapsed time.Duration)
	// Snapshot returns a copy of all 16 kHz mono float32 samples captured so far.
	Snapshot() []float32
	// Stop ends recording and returns captured 16 kHz mono float32 samples in [-1, 1].
	Stop() ([]float32, error)
	// Cancel aborts recording and discards buffered audio.
	Cancel() error
}

// Recorder starts on-demand microphone capture sessions.
type Recorder interface {
	Start(ctx context.Context) (Session, error)
}

// PipeWireRecorder spawns `pw-record` only while a recording session is active,
// avoiding idle microphone open penalties on laptops.
type PipeWireRecorder struct {
	SampleRate  int           // default 16000
	Target      string        // optional PipeWire target node name (empty = default source)
	MaxDuration time.Duration // safety cap (default 120s)
	Binary      string        // default "pw-record"
}

// Start launches `pw-record` writing raw 32-bit float little-endian mono PCM to stdout.
func (r PipeWireRecorder) Start(ctx context.Context) (Session, error) {
	sr := r.SampleRate
	if sr <= 0 {
		sr = 16000
	}
	maxDur := r.MaxDuration
	if maxDur <= 0 {
		maxDur = 120 * time.Second
	}
	bin := r.Binary
	if bin == "" {
		bin = "pw-record"
	}

	args := []string{
		"--format", "f32",
		"--rate", fmt.Sprintf("%d", sr),
		"--channels", "1",
		"--raw",
	}
	if r.Target != "" {
		args = append(args, "--target", r.Target)
	}
	args = append(args, "-")

	cmdCtx, cancel := context.WithTimeout(ctx, maxDur)
	cmd := exec.CommandContext(cmdCtx, bin, args...)
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		cancel()
		return nil, fmt.Errorf("pw-record stdout pipe: %w", err)
	}
	if err := cmd.Start(); err != nil {
		cancel()
		return nil, fmt.Errorf("start %s: %w", bin, err)
	}

	maxSamples := int(maxDur.Seconds()) * sr
	sess := &pwSession{
		cmd:        cmd,
		cancel:     cancel,
		maxSamples: maxSamples,
		startedAt:  time.Now(),
		done:       make(chan struct{}),
	}
	go sess.readLoop(stdout)
	return sess, nil
}

type pwSession struct {
	cmd        *exec.Cmd
	cancel     context.CancelFunc
	maxSamples int
	startedAt  time.Time

	mu      sync.Mutex
	samples []float32
	level   float32
	readErr error
	stopped bool
	done    chan struct{}
}

func rmsToLevel(sumSq float64, count int) float32 {
	if count <= 0 || sumSq <= 0 {
		return 0
	}
	rms := math.Sqrt(sumSq / float64(count))
	if rms <= 1e-6 {
		return 0
	}
	db := 20.0 * math.Log10(rms)
	// Map [-66 dB, -18 dB] -> [0, 1] so quiet raw MEMS array mics animate cleanly
	// while room floor stays near zero.
	norm := (db + 66.0) / 48.0
	if norm < 0 {
		return 0
	}
	if norm > 1 {
		return 1
	}
	return float32(norm)
}

func (s *pwSession) readLoop(r io.Reader) {
	defer close(s.done)
	buf := make([]byte, 4096) // ~64ms at 16 kHz f32le mono
	var carry [4]byte
	carryLen := 0

	for {
		n, err := r.Read(buf)
		if n > 0 {
			chunk := buf[:n]
			var sumSq float64
			var count int

			s.mu.Lock()
			idx := 0
			if carryLen > 0 {
				need := 4 - carryLen
				if len(chunk) < need {
					copy(carry[carryLen:], chunk)
					carryLen += len(chunk)
					idx = len(chunk)
				} else {
					copy(carry[carryLen:], chunk[:need])
					idx = need
					carryLen = 0
					f := math.Float32frombits(binary.LittleEndian.Uint32(carry[:]))
					if math.IsNaN(float64(f)) || math.IsInf(float64(f), 0) {
						f = 0
					}
					sumSq += float64(f) * float64(f)
					count++
					if len(s.samples) < s.maxSamples {
						s.samples = append(s.samples, f)
					}
				}
			}
			for ; idx+3 < len(chunk); idx += 4 {
				f := math.Float32frombits(binary.LittleEndian.Uint32(chunk[idx : idx+4]))
				if math.IsNaN(float64(f)) || math.IsInf(float64(f), 0) {
					f = 0
				}
				sumSq += float64(f) * float64(f)
				count++
				if len(s.samples) < s.maxSamples {
					s.samples = append(s.samples, f)
				}
			}
			if idx < len(chunk) {
				carryLen = copy(carry[:], chunk[idx:])
			}
			if count > 0 {
				lvl := rmsToLevel(sumSq, count)
				// Fast attack, gentle release.
				if lvl > s.level {
					s.level = lvl
				} else {
					s.level = s.level*0.65 + lvl*0.35
				}
			}
			s.mu.Unlock()
		}
		if err != nil {
			if !errors.Is(err, io.EOF) {
				s.mu.Lock()
				s.readErr = err
				s.mu.Unlock()
			}
			return
		}
	}
}

func (s *pwSession) Metrics() (int, float32, time.Duration) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.samples), s.level, time.Since(s.startedAt)
}

func (s *pwSession) Snapshot() []float32 {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]float32, len(s.samples))
	copy(out, s.samples)
	return out
}

func (s *pwSession) terminate() {
	if s.cmd.Process != nil {
		// SIGINT lets pw-record flush its final PipeWire quantum cleanly.
		_ = s.cmd.Process.Signal(syscall.SIGINT)
	}
	select {
	case <-s.done:
	case <-time.After(1500 * time.Millisecond):
		s.cancel()
		<-s.done
	}
	_ = s.cmd.Wait()
	s.cancel()
}

func (s *pwSession) Stop() ([]float32, error) {
	s.mu.Lock()
	if s.stopped {
		s.mu.Unlock()
		return nil, errors.New("recording session already stopped")
	}
	s.stopped = true
	s.mu.Unlock()

	s.terminate()

	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]float32, len(s.samples))
	copy(out, s.samples)
	return out, nil
}

func (s *pwSession) Cancel() error {
	s.mu.Lock()
	if s.stopped {
		s.mu.Unlock()
		return nil
	}
	s.stopped = true
	s.mu.Unlock()

	s.cancel()
	<-s.done
	_ = s.cmd.Wait()

	s.mu.Lock()
	s.samples = nil
	s.level = 0
	s.mu.Unlock()
	return nil
}
