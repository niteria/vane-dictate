// Package engine wraps vane-dictate's ANE speech-to-text runtimes (Parakeet-TDT,
// Whisper, and Moonshine) built on vane's pkg/ane SDK behind a unified Engine
// interface with automatic bundle-format detection and long-audio silence-aware
// chunking.
package engine

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/aurora-silicon/vane/pkg/ane"
	"github.com/niteria/vane-dictate/internal/moonshine"
	"github.com/niteria/vane-dictate/internal/parakeet"
	"github.com/niteria/vane-dictate/internal/whisper"
)

// ErrNoMatchingDevice is returned when no compatible Linux accel/ane device is found.
var ErrNoMatchingDevice = ane.ErrNoMatchingDevice

// Kind identifies the underlying vane STT model architecture.
type Kind string

const (
	KindAuto      Kind = "auto"
	KindParakeet  Kind = "parakeet"
	KindWhisper   Kind = "whisper"
	KindMoonshine Kind = "moonshine"
)

// Options controls how an ANE STT bundle is opened.
type Options struct {
	Kind    Kind   // "auto" (default), "parakeet", "whisper", or "moonshine"
	Device  string // explicit /dev/accel/accel* path (empty auto-discovers)
	InPlace bool   // use mmap in-place ANE surface execution
}

// Request carries per-utterance transcription parameters.
type Request struct {
	Language string // Whisper language hint (e.g. "en", "pl"); ignored by Parakeet/Moonshine
	Task     string // Whisper task: "transcribe" (default) or "translate"
}

// Result summarizes a completed transcription (possibly across multiple chunks).
type Result struct {
	Text           string  `json:"text"`
	Kind           Kind    `json:"kind"`
	ModelName      string  `json:"model_name"`
	ResidencyMode  string  `json:"residency_mode,omitempty"`
	AudioDurationS float64 `json:"audio_duration_s"`
	TotalMS        float64 `json:"total_ms"`
	Chunks         int     `json:"chunks"`
}

// Engine is an open, resident (or phase-swapped) ANE STT engine ready to transcribe
// 16 kHz mono float32 audio samples normalized to [-1, 1].
type Engine interface {
	Kind() Kind
	ModelName() string
	SampleRate() int
	MaxBucketSamples() int
	TranscribeBucket(samples []float32, req Request) (Result, error)
	Close() error
}

// Loader opens a fresh Engine instance on demand (used by the daemon for lazy
// loading, idle auto-unload, and suspend/resume recovery).
type Loader func() (Engine, error)

// DetectKind inspects a model bundle directory or manifest path and determines
// whether it is a Parakeet-TDT, Whisper, or Moonshine bundle.
func DetectKind(modelPath string) (Kind, error) {
	info, err := os.Stat(modelPath)
	if err != nil {
		return "", fmt.Errorf("stat model path %q: %w", modelPath, err)
	}
	if !info.IsDir() {
		base := strings.ToLower(filepath.Base(modelPath))
		if base == "whisper.json" {
			return KindWhisper, nil
		}
		return detectManifestJSON(modelPath)
	}
	if _, err := os.Stat(filepath.Join(modelPath, "whisper.json")); err == nil {
		return KindWhisper, nil
	}
	manifestPath := filepath.Join(modelPath, "manifest.json")
	if _, err := os.Stat(manifestPath); err == nil {
		return detectManifestJSON(manifestPath)
	}
	return "", fmt.Errorf("model directory %q contains neither whisper.json nor manifest.json", modelPath)
}

func detectManifestJSON(path string) (Kind, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return "", fmt.Errorf("read manifest %q: %w", path, err)
	}
	var probe map[string]json.RawMessage
	if err := json.Unmarshal(raw, &probe); err != nil {
		return "", fmt.Errorf("parse manifest %q: %w", path, err)
	}
	if _, ok := probe["pred_step"]; ok {
		return KindParakeet, nil
	}
	if _, ok := probe["joint_step"]; ok {
		return KindParakeet, nil
	}
	if _, ok := probe["durations"]; ok {
		return KindParakeet, nil
	}
	if _, ok := probe["cross_kv"]; ok {
		if _, hasLM := probe["lm_head_chunks"]; hasLM {
			return KindWhisper, nil
		}
		return KindMoonshine, nil
	}
	if _, ok := probe["max_samples"]; ok {
		return KindMoonshine, nil
	}
	if _, ok := probe["decoder_chunks"]; ok {
		return KindWhisper, nil
	}
	return "", fmt.Errorf("could not determine model kind from manifest %q", path)
}

// Open opens a Parakeet-TDT, Whisper, or Moonshine ANE bundle using vane's Linux
// accel/ane libraries.
func Open(modelPath string, opts Options) (Engine, error) {
	if modelPath == "" {
		return nil, errors.New("model path is required")
	}
	kind := opts.Kind
	if kind == "" || kind == KindAuto {
		var err error
		kind, err = DetectKind(modelPath)
		if err != nil {
			return nil, err
		}
	}

	switch kind {
	case KindParakeet:
		eng, err := parakeet.Open(modelPath, parakeet.EngineOptions{
			Device:  opts.Device,
			InPlace: opts.InPlace,
		})
		if err != nil {
			return nil, err
		}
		return &parakeetAdapter{eng: eng}, nil

	case KindWhisper:
		eng, err := whisper.Open(modelPath, whisper.EngineOptions{
			Device:  opts.Device,
			InPlace: opts.InPlace,
		})
		if err != nil {
			return nil, err
		}
		return &whisperAdapter{eng: eng}, nil

	case KindMoonshine:
		eng, err := moonshine.Open(modelPath, moonshine.EngineOptions{
			Device:  opts.Device,
			InPlace: opts.InPlace,
		})
		if err != nil {
			return nil, err
		}
		return &moonshineAdapter{eng: eng}, nil

	default:
		return nil, fmt.Errorf("unsupported model kind %q (want auto, parakeet, whisper, or moonshine)", kind)
	}
}

type parakeetAdapter struct {
	eng *parakeet.ParakeetEngine
}

func (a *parakeetAdapter) Kind() Kind            { return KindParakeet }
func (a *parakeetAdapter) ModelName() string     { return a.eng.Manifest().ModelName }
func (a *parakeetAdapter) ResidencyMode() string { return a.eng.ResidencyMode() }
func (a *parakeetAdapter) SampleRate() int       { return a.eng.Manifest().Mel.SampleRate }
func (a *parakeetAdapter) MaxBucketSamples() int {
	m := a.eng.Manifest()
	// Leave one STFT hop of margin so mel length stays strictly within TMel.
	n := (m.TMel - 1) * m.Mel.HopLength
	if n <= 0 {
		return m.TMel * m.Mel.HopLength
	}
	return n
}

func (a *parakeetAdapter) TranscribeBucket(samples []float32, _ Request) (Result, error) {
	res, err := a.eng.TranscribeSamples(samples, parakeet.TranscribeConfig{}, nil)
	if err != nil {
		return Result{}, err
	}
	return Result{
		Text:           strings.TrimSpace(res.Text),
		Kind:           KindParakeet,
		ModelName:      a.ModelName(),
		ResidencyMode:  res.ResidencyMode,
		AudioDurationS: res.AudioDurationS,
		TotalMS:        res.TotalMS,
		Chunks:         1,
	}, nil
}

func (a *parakeetAdapter) Close() error { return a.eng.Close() }

type whisperAdapter struct {
	eng *whisper.WhisperEngine
}

func (a *whisperAdapter) Kind() Kind            { return KindWhisper }
func (a *whisperAdapter) ModelName() string     { return a.eng.Manifest().ModelName }
func (a *whisperAdapter) SampleRate() int       { return whisper.WhisperSampleRate }
func (a *whisperAdapter) MaxBucketSamples() int { return whisper.WhisperNSamples }

func (a *whisperAdapter) TranscribeBucket(samples []float32, req Request) (Result, error) {
	lang := req.Language
	if lang == "" {
		lang = "en"
	}
	task := req.Task
	if task == "" {
		task = "transcribe"
	}
	res, err := a.eng.TranscribeSamples(samples, whisper.TranscribeConfig{
		Lang: lang,
		Task: task,
	}, nil)
	if err != nil {
		return Result{}, err
	}
	return Result{
		Text:           strings.TrimSpace(res.Text),
		Kind:           KindWhisper,
		ModelName:      a.ModelName(),
		AudioDurationS: res.AudioDurationS,
		TotalMS:        res.TotalMS,
		Chunks:         1,
	}, nil
}

func (a *whisperAdapter) Close() error { return a.eng.Close() }

type moonshineAdapter struct {
	eng *moonshine.MoonshineEngine
}

func (a *moonshineAdapter) Kind() Kind            { return KindMoonshine }
func (a *moonshineAdapter) ModelName() string     { return a.eng.Manifest().ModelName }
func (a *moonshineAdapter) ResidencyMode() string { return a.eng.ResidencyMode() }
func (a *moonshineAdapter) SampleRate() int       { return a.eng.Manifest().SampleRate }
func (a *moonshineAdapter) MaxBucketSamples() int { return a.eng.Manifest().MaxSamples }

func (a *moonshineAdapter) TranscribeBucket(samples []float32, _ Request) (Result, error) {
	res, err := a.eng.TranscribePCM(samples, moonshine.TranscribeConfig{}, nil)
	if err != nil {
		return Result{}, err
	}
	return Result{
		Text:           strings.TrimSpace(res.Text),
		Kind:           KindMoonshine,
		ModelName:      a.ModelName(),
		ResidencyMode:  res.ResidencyMode,
		AudioDurationS: res.AudioDurationS,
		TotalMS:        res.TotalMS,
		Chunks:         1,
	}, nil
}

func (a *moonshineAdapter) Close() error { return a.eng.Close() }
