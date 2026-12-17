package engine

import (
	"fmt"
	"math"
	"strings"
	"unicode"
)

const (
	// MinSpeechDurationS skips accidental sub-100ms hotkey taps without running ANE.
	MinSpeechDurationS = 0.10
	// silenceWindowSamples is the 100ms RMS frame used to find quiet split boundaries.
	silenceWindowMS = 100
)

// AudioWindow describes a [Start, End) sample range inside a PCM slice.
type AudioWindow struct {
	Start int
	End   int
}

// OverlapSamples returns the recommended audio overlap (up to 1.0s or 20% of maxBucket)
// between consecutive windows so words straddling a bucket boundary stay intact in
// at least one window and can be seamlessly deduplicated by StitchOverlappedText.
func OverlapSamples(sampleRate, maxBucket int) int {
	if sampleRate <= 0 || maxBucket <= 0 {
		return 0
	}
	ov := maxBucket / 5
	if maxOv := sampleRate; ov > maxOv {
		ov = maxOv
	}
	return ov
}

// FindQuietSplit finds the lowest-energy (quietest) 100ms frame in the final 25% of
// samples[:maxBucket] and returns the split index relative to samples[0].
func FindQuietSplit(samples []float32, sampleRate, maxBucket int) int {
	if maxBucket <= 0 || len(samples) <= maxBucket {
		return len(samples)
	}
	winLen := (sampleRate * silenceWindowMS) / 1000
	if winLen < 1 {
		winLen = 1
	}
	step := winLen / 2
	if step < 1 {
		step = 1
	}

	searchStart := (maxBucket * 3) / 4
	searchEnd := maxBucket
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
	if bestSplit <= 0 {
		return maxBucket
	}
	return bestSplit
}

// SplitLongAudioOverlapped partitions samples into overlapping windows each of length
// <= maxBucket. Each split seeks the quietest 100ms energy valley in the final 25%
// of the current window, and the next window rewinds by OverlapSamples so no word is
// clipped across bucket boundaries.
func SplitLongAudioOverlapped(samples []float32, sampleRate, maxBucket int) []AudioWindow {
	if maxBucket <= 0 || len(samples) <= maxBucket {
		return []AudioWindow{{Start: 0, End: len(samples)}}
	}
	overlap := OverlapSamples(sampleRate, maxBucket)
	minStep := maxBucket / 2
	if minStep < 1 {
		minStep = 1
	}

	var out []AudioWindow
	offset := 0
	for offset < len(samples) {
		remaining := len(samples) - offset
		if remaining <= maxBucket {
			out = append(out, AudioWindow{Start: offset, End: len(samples)})
			break
		}
		splitRel := FindQuietSplit(samples[offset:offset+maxBucket], sampleRate, maxBucket)
		end := offset + splitRel
		out = append(out, AudioWindow{Start: offset, End: end})

		nextOffset := end - overlap
		if nextOffset < offset+minStep {
			nextOffset = offset + minStep
		}
		offset = nextOffset
	}
	return out
}

func normalizeMatchWord(w string) string {
	trimmed := strings.TrimFunc(w, func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r)
	})
	return strings.ToLower(trimmed)
}

// StitchOverlappedText merges two consecutive overlapped ASR window transcripts,
// deduplicating any overlapping word sequence at the boundary (preserving Unicode
// letters such as Polish diacritics and preferring the fresher trailing context).
func StitchOverlappedText(prev, next string) string {
	prev = strings.TrimSpace(prev)
	next = strings.TrimSpace(next)
	if prev == "" {
		return next
	}
	if next == "" {
		return prev
	}

	pw := strings.Fields(prev)
	nw := strings.Fields(next)
	if len(pw) == 0 {
		return next
	}
	if len(nw) == 0 {
		return prev
	}

	pn := make([]string, len(pw))
	for i, w := range pw {
		pn[i] = normalizeMatchWord(w)
	}
	nn := make([]string, len(nw))
	for i, w := range nw {
		nn[i] = normalizeMatchWord(w)
	}

	bestK := 0
	bestDropPrev := 0
	bestDropNext := 0
	bestPenalty := 999

	maxK := min(len(pw), len(nw))
	if maxK > 12 {
		maxK = 12
	}

	for dropPrev := 0; dropPrev <= 1; dropPrev++ {
		pEnd := len(pw) - dropPrev
		if pEnd <= 0 {
			continue
		}
		for dropNext := 0; dropNext <= 1; dropNext++ {
			if dropNext >= len(nw) {
				continue
			}
			lim := min(pEnd, len(nw)-dropNext)
			if lim > maxK {
				lim = maxK
			}
			for k := lim; k >= 1; k-- {
				// Require >= 2 matching words when dropping a clipped boundary word,
				// unless the single matched word is reasonably distinctive (>= 4 runes).
				if dropPrev+dropNext > 0 && k == 1 && len([]rune(nn[dropNext])) < 4 {
					continue
				}
				matched := true
				for j := 0; j < k; j++ {
					a := pn[pEnd-k+j]
					b := nn[dropNext+j]
					if a == "" || a != b {
						matched = false
						break
					}
				}
				if !matched {
					continue
				}
				pen := dropPrev + dropNext
				if k > bestK || (k == bestK && pen < bestPenalty) {
					bestK = k
					bestDropPrev = dropPrev
					bestDropNext = dropNext
					bestPenalty = pen
				}
				break
			}
		}
	}

	if bestK == 0 {
		return prev + " " + next
	}
	// Keep prev's mid-sentence casing for the first (bestK - 1) matched overlap words,
	// and take the final matched word + tail from next so trailing punctuation/unclipped
	// endings come from the fresher window.
	left := pw[:len(pw)-bestDropPrev-1]
	right := nw[bestDropNext+bestK-1:]
	merged := make([]string, 0, len(left)+len(right))
	merged = append(merged, left...)
	merged = append(merged, right...)
	return strings.Join(merged, " ")
}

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

	windows := SplitLongAudioOverlapped(samples, sr, maxBucket)
	var (
		stitched string
		totalMS  float64
		mode     string
	)
	for i, w := range windows {
		ch := samples[w.Start:w.End]
		if len(ch) < minSamples {
			continue
		}
		res, err := eng.TranscribeBucket(NormalizeQuietSpeech(ch), req)
		if err != nil {
			return Result{}, fmt.Errorf("chunk %d/%d: %w", i+1, len(windows), err)
		}
		totalMS += res.TotalMS
		if res.ResidencyMode != "" {
			mode = res.ResidencyMode
		}
		if txt := strings.TrimSpace(res.Text); txt != "" {
			stitched = StitchOverlappedText(stitched, txt)
		}
	}

	return Result{
		Text:           stitched,
		Kind:           eng.Kind(),
		ModelName:      eng.ModelName(),
		ResidencyMode:  mode,
		AudioDurationS: float64(len(samples)) / float64(sr),
		TotalMS:        totalMS,
		Chunks:         len(windows),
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
