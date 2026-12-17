package engine

import (
	"fmt"
	"math"
	"strings"
)

const (
	// MinSpeechDurationS skips accidental sub-100ms hotkey taps without running ANE.
	MinSpeechDurationS = 0.10
	// silenceWindowSamples is the 100ms RMS frame used to find quiet split boundaries.
	silenceWindowMS = 100
)

// PeakAmplitude returns the maximum absolute sample amplitude in samples.
func PeakAmplitude(samples []float32) float32 {
	var peak float32
	for _, s := range samples {
		if s < 0 {
			s = -s
		}
		if s > peak {
			peak = s
		}
	}
	return peak
}

// NormalizeQuietSpeech gently boosts low-gain raw microphone audio (such as
// unboosted Apple AOP MEMS array mics) toward a healthy 0.25 peak, capped at
// 16x (+24 dB), while leaving near-digital-zero silence untouched.
func NormalizeQuietSpeech(samples []float32) []float32 {
	peak := PeakAmplitude(samples)
	if peak < 0.00015 || peak >= 0.15 {
		return samples
	}
	gain := float32(0.25) / peak
	if gain > 16.0 {
		gain = 16.0
	}
	out := make([]float32, len(samples))
	for i, s := range samples {
		v := s * gain
		if v > 1.0 {
			v = 1.0
		} else if v < -1.0 {
			v = -1.0
		}
		out[i] = v
	}
	return out
}

// Transcribe runs an arbitrary-length 16 kHz mono float32 utterance through eng,
// automatically splitting audio longer than eng.MaxBucketSamples() on quiet
// pauses in the final 25% of each bucket window.
func Transcribe(eng Engine, samples []float32, req Request) (Result, error) {
	if eng == nil {
		return Result{}, fmt.Errorf("nil engine")
	}
	sr := eng.SampleRate()
	if sr <= 0 {
		sr = 16000
	}
	minSamples := int(float64(sr) * MinSpeechDurationS)
	if len(samples) < minSamples {
		return Result{
			Kind:           eng.Kind(),
			ModelName:      eng.ModelName(),
			AudioDurationS: float64(len(samples)) / float64(sr),
			Chunks:         0,
		}, nil
	}

	maxBucket := eng.MaxBucketSamples()
	if maxBucket <= 0 || len(samples) <= maxBucket {
		return eng.TranscribeBucket(NormalizeQuietSpeech(samples), req)
	}

	chunks := SplitLongAudio(samples, sr, maxBucket)
	var (
		parts   []string
		totalMS float64
		mode    string
	)
	for i, ch := range chunks {
		if len(ch) < minSamples {
			continue
		}
		res, err := eng.TranscribeBucket(NormalizeQuietSpeech(ch), req)
		if err != nil {
			return Result{}, fmt.Errorf("chunk %d/%d: %w", i+1, len(chunks), err)
		}
		totalMS += res.TotalMS
		if res.ResidencyMode != "" {
			mode = res.ResidencyMode
		}
		if txt := strings.TrimSpace(res.Text); txt != "" {
			parts = append(parts, txt)
		}
	}

	return Result{
		Text:           strings.Join(parts, " "),
		Kind:           eng.Kind(),
		ModelName:      eng.ModelName(),
		ResidencyMode:  mode,
		AudioDurationS: float64(len(samples)) / float64(sr),
		TotalMS:        totalMS,
		Chunks:         len(chunks),
	}, nil
}

// SplitLongAudio partitions samples into contiguous slices each of length <= maxBucket,
// choosing the lowest-energy (quietest) 100ms frame in the last 25% of each window
// to avoid splitting mid-word.
func SplitLongAudio(samples []float32, sampleRate, maxBucket int) [][]float32 {
	if maxBucket <= 0 || len(samples) <= maxBucket {
		return [][]float32{samples}
	}
	winLen := (sampleRate * silenceWindowMS) / 1000
	if winLen < 1 {
		winLen = 1
	}
	step := winLen / 2
	if step < 1 {
		step = 1
	}

	var out [][]float32
	offset := 0
	for offset < len(samples) {
		remaining := len(samples) - offset
		if remaining <= maxBucket {
			out = append(out, samples[offset:])
			break
		}

		// Search the final 25% of the bucket window for the quietest frame.
		searchStart := offset + (maxBucket*3)/4
		searchEnd := offset + maxBucket
		bestSplit := searchEnd
		bestEnergy := math.Inf(1)

		if searchEnd-searchStart >= winLen {
			for pos := searchStart; pos+winLen <= searchEnd; pos += step {
				var sumSq float64
				for i := pos; i < pos+winLen; i++ {
					v := float64(samples[i])
					sumSq += v * v
				}
				if sumSq < bestEnergy {
					bestEnergy = sumSq
					bestSplit = pos + winLen/2
				}
			}
		}

		if bestSplit <= offset {
			bestSplit = offset + maxBucket
		}
		out = append(out, samples[offset:bestSplit])
		offset = bestSplit
	}
	return out
}
