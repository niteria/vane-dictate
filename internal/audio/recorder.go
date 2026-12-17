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
	"os/exec"
	"sync"
	"syscall"
	"time"
)

// Session is an active microphone recording session.
type Session interface {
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

// Start launches `pw-record` writing raw signed 16-bit little-endian mono PCM to stdout.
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
		"--format", "s16",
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
		done:       make(chan struct{}),
	}
	go sess.readLoop(stdout)
	return sess, nil
}

type pwSession struct {
	cmd        *exec.Cmd
	cancel     context.CancelFunc
	maxSamples int

	mu      sync.Mutex
	samples []float32
	readErr error
	stopped bool
	done    chan struct{}
}

func (s *pwSession) readLoop(r io.Reader) {
	defer close(s.done)
	buf := make([]byte, 4096)
	var carry byte
	hasCarry := false

	for {
		n, err := r.Read(buf)
		if n > 0 {
			chunk := buf[:n]
			s.mu.Lock()
			idx := 0
			if hasCarry {
				val := int16(binary.LittleEndian.Uint16([]byte{carry, chunk[0]}))
				if len(s.samples) < s.maxSamples {
					s.samples = append(s.samples, float32(val)/32768.0)
				}
				idx = 1
				hasCarry = false
			}
			for ; idx+1 < len(chunk); idx += 2 {
				val := int16(binary.LittleEndian.Uint16(chunk[idx : idx+2]))
				if len(s.samples) < s.maxSamples {
					s.samples = append(s.samples, float32(val)/32768.0)
				}
			}
			if idx < len(chunk) {
				carry = chunk[idx]
				hasCarry = true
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
	s.mu.Unlock()
	return nil
}
