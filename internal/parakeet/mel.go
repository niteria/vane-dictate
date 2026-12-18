package parakeet

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
)

// KSDATAFORMAT_SUBTYPE_PCM GUID ({00000001-0000-0010-8000-00aa00389b71}).
var ksDataFormatSubtypePCM = [16]byte{
	0x01, 0x00, 0x00, 0x00,
	0x00, 0x00, 0x10, 0x00,
	0x80, 0x00, 0x00, 0xaa,
	0x00, 0x38, 0x9b, 0x71,
}

const (
	ParakeetSampleRate   = 16000
	ParakeetNFFT         = 512
	ParakeetWinLength    = 400
	ParakeetHopLength    = 160
	ParakeetNumMelBins   = 128
	ParakeetPreemphasis  = 0.97
	ParakeetLogZeroGuard = 1.0 / (1 << 24) // 2^-24
	ParakeetNormEps      = 1e-5
)

// DefaultMelConfig returns the exact NeMo AudioToMelSpectrogramPreprocessor /
// ParakeetFeatureExtractor 128-Mel frontend configuration.
func DefaultMelConfig() MelConfig {
	return MelConfig{
		SampleRate:   ParakeetSampleRate,
		NumMelBins:   ParakeetNumMelBins,
		NFFT:         ParakeetNFFT,
		WinLength:    ParakeetWinLength,
		HopLength:    ParakeetHopLength,
		Preemphasis:  ParakeetPreemphasis,
		Window:       "hann_symmetric",
		MelScale:     "slaney",
		LogZeroGuard: ParakeetLogZeroGuard,
		Normalize:    "per_feature_ddof1",
		NormEps:      ParakeetNormEps,
	}
}

// ReadWAV16kMono parses a 16-bit PCM (or WAVE_FORMAT_EXTENSIBLE PCM) 16 kHz RIFF/WAVE
// file, handling arbitrary auxiliary chunks (LIST, JUNK, fact, INFO, etc.) and odd-sized
// RIFF chunk padding safely using uint64 offsets. Multi-channel audio is averaged to mono;
// samples are normalized to [-1.0, 1.0) via int16 / 32768.0.
func ReadWAV16kMono(path string) ([]float32, error) {
	return ReadWAVMono(path, ParakeetSampleRate)
}

// ReadWAVMono reads a 16-bit PCM WAV file requiring wantSampleRate Hz.
func ReadWAVMono(path string, wantSampleRate int) ([]float32, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read wav %q: %w", path, err)
	}
	samples, err := ParseWAVMono(raw, wantSampleRate)
	if err != nil {
		return nil, fmt.Errorf("parse wav %q: %w", path, err)
	}
	return samples, nil
}

// ParseWAV16kMono parses raw RIFF/WAVE bytes into normalized 16 kHz mono float32 samples.
func ParseWAV16kMono(raw []byte) ([]float32, error) {
	return ParseWAVMono(raw, ParakeetSampleRate)
}

// ParseWAVMono parses raw RIFF/WAVE bytes into normalized mono float32 samples at wantSampleRate Hz.
func ParseWAVMono(raw []byte, wantSampleRate int) ([]float32, error) {
	if wantSampleRate <= 0 {
		return nil, fmt.Errorf("expected sample rate %d must be positive", wantSampleRate)
	}
	if len(raw) < 12 {
		return nil, fmt.Errorf("wav too short (%d bytes)", len(raw))
	}
	if string(raw[0:4]) != "RIFF" || string(raw[8:12]) != "WAVE" {
		return nil, fmt.Errorf("not a RIFF/WAVE file (header %q/%q)", string(raw[0:4]), string(raw[8:12]))
	}

	var (
		hasFmt        bool
		hasData       bool
		audioFormat   uint16
		numChannels   uint16
		sampleRate    uint32
		bitsPerSample uint16
		pcmData       []byte
	)

	off := uint64(12)
	totalLen := uint64(len(raw))
	for off+8 <= totalLen {
		chunkID := string(raw[off : off+4])
		chunkSize := uint64(binary.LittleEndian.Uint32(raw[off+4 : off+8]))
		off += 8
		avail := totalLen - off
		payloadLen := chunkSize
		if payloadLen > avail {
			if chunkID == "data" {
				// Tolerate streaming/truncated WAV headers where data chunk size exceeds EOF.
				payloadLen = avail
			} else {
				return nil, fmt.Errorf("wav chunk %q truncated (%d > %d available)", chunkID, chunkSize, avail)
			}
		}
		payload := raw[off : off+payloadLen]

		switch chunkID {
		case "fmt ":
			if len(payload) < 16 {
				return nil, fmt.Errorf("wav fmt chunk too short (%d bytes)", len(payload))
			}
			audioFormat = binary.LittleEndian.Uint16(payload[0:2])
			numChannels = binary.LittleEndian.Uint16(payload[2:4])
			sampleRate = binary.LittleEndian.Uint32(payload[4:8])
			bitsPerSample = binary.LittleEndian.Uint16(payload[14:16])
			if audioFormat == 0xFFFE { // WAVE_FORMAT_EXTENSIBLE
				if len(payload) < 40 {
					return nil, fmt.Errorf("wav WAVE_FORMAT_EXTENSIBLE fmt chunk too short (%d bytes)", len(payload))
				}
				if !bytes.Equal(payload[24:40], ksDataFormatSubtypePCM[:]) {
					return nil, fmt.Errorf("unsupported wav WAVE_FORMAT_EXTENSIBLE subformat GUID %x (expected PCM)", payload[24:40])
				}
				audioFormat = 1
			}
			hasFmt = true
		case "data":
			pcmData = payload
			hasData = true
		}

		// RIFF chunks are word-aligned (padded to an even byte boundary).
		step := chunkSize
		if step&1 == 1 {
			step++
		}
		if step > totalLen-off {
			break
		}
		off += step
	}

	if !hasFmt {
		return nil, errors.New("wav missing fmt chunk")
	}
	if !hasData {
		return nil, errors.New("wav missing data chunk")
	}
	if audioFormat != 1 {
		return nil, fmt.Errorf("unsupported wav audio format %d (expected 1 = PCM)", audioFormat)
	}
	if numChannels == 0 {
		return nil, errors.New("wav has 0 channels")
	}
	if int(sampleRate) != wantSampleRate {
		return nil, fmt.Errorf("unsupported wav sample rate %d Hz (expected %d Hz)", sampleRate, wantSampleRate)
	}
	if bitsPerSample != 16 {
		return nil, fmt.Errorf("unsupported wav bits_per_sample %d (expected 16)", bitsPerSample)
	}

	frameBytes := int(numChannels) * 2
	nFrames := len(pcmData) / frameBytes
	out := make([]float32, nFrames)
	if numChannels == 1 {
		const inv32768 = float32(1.0 / 32768.0)
		for i := 0; i < nFrames; i++ {
			s := int16(binary.LittleEndian.Uint16(pcmData[2*i:]))
			out[i] = float32(s) * inv32768
		}
		return out, nil
	}

	invScale := 1.0 / (32768.0 * float64(numChannels))
	ch := int(numChannels)
	for i := 0; i < nFrames; i++ {
		var sum float64
		base := i * frameBytes
		for c := 0; c < ch; c++ {
			s := int16(binary.LittleEndian.Uint16(pcmData[base+2*c:]))
			sum += float64(s)
		}
		out[i] = float32(sum * invScale)
	}
	return out, nil
}

// slaneyHzToMel converts frequency in Hz to the librosa Slaney Mel scale (htk=false).
func slaneyHzToMel(f float64) float64 {
	const (
		fMin      = 0.0
		fSp       = 200.0 / 3.0
		minLogHz  = 1000.0
		minLogMel = (minLogHz - fMin) / fSp // 15.0
	)
	logStep := math.Log(6.4) / 27.0
	if f >= minLogHz {
		return minLogMel + math.Log(f/minLogHz)/logStep
	}
	return (f - fMin) / fSp
}

// slaneyMelToHz converts a librosa Slaney Mel value back to frequency in Hz.
func slaneyMelToHz(m float64) float64 {
	const (
		fMin      = 0.0
		fSp       = 200.0 / 3.0
		minLogHz  = 1000.0
		minLogMel = (minLogHz - fMin) / fSp // 15.0
	)
	logStep := math.Log(6.4) / 27.0
	if m >= minLogMel {
		return minLogHz * math.Exp(logStep*(m-minLogMel))
	}
	return fMin + fSp*m
}

// BuildSlaneyMelFilterbank constructs the exact librosa Slaney-normalized triangular
// Mel filterbank matrix of shape [nMels, nFFT/2+1] (row-major float64) with htk=false,
// norm="slaney", fmin=0, fmax=sampleRate/2.
func BuildSlaneyMelFilterbank(nMels, nFFT, sampleRate int) ([]float64, error) {
	if nMels <= 0 {
		return nil, fmt.Errorf("nMels %d must be positive", nMels)
	}
	if nFFT <= 0 || nFFT%2 != 0 {
		return nil, fmt.Errorf("nFFT %d must be a positive even integer", nFFT)
	}
	if sampleRate <= 0 {
		return nil, fmt.Errorf("sampleRate %d must be positive", sampleRate)
	}

	nFreqs := nFFT/2 + 1
	fftFreqs := make([]float64, nFreqs)
	nyquist := float64(sampleRate) / 2.0
	for k := 0; k < nFreqs; k++ {
		fftFreqs[k] = float64(k) * nyquist / float64(nFreqs-1)
	}

	minMel := slaneyHzToMel(0.0)
	maxMel := slaneyHzToMel(nyquist)
	nPts := nMels + 2
	filterFreqs := make([]float64, nPts)
	for i := 0; i < nPts; i++ {
		m := minMel + (maxMel-minMel)*float64(i)/float64(nPts-1)
		filterFreqs[i] = slaneyMelToHz(m)
	}

	weights := make([]float64, nMels*nFreqs)
	for m := 0; m < nMels; m++ {
		fLeft := filterFreqs[m]
		fCenter := filterFreqs[m+1]
		fRight := filterFreqs[m+2]
		enorm := 2.0 / (fRight - fLeft)
		dLeft := fCenter - fLeft
		dRight := fRight - fCenter
		rowOff := m * nFreqs
		for k := 0; k < nFreqs; k++ {
			f := fftFreqs[k]
			lower := (f - fLeft) / dLeft
			upper := (fRight - f) / dRight
			w := lower
			if upper < w {
				w = upper
			}
			if w > 0 {
				weights[rowOff+k] = w * enorm
			}
		}
	}
	return weights, nil
}

// radix2FFTPlan holds precomputed bit-reversal indices and twiddle factors for a
// power-of-two radix-2 Cooley-Tukey DIT FFT (used for NeMo's 512-pt STFT).
type radix2FFTPlan struct {
	n      int
	bitRev []int
	twRe   []float64 // length n/2: cos(-2*pi*k/n)
	twIm   []float64 // length n/2: sin(-2*pi*k/n)
}

func newRadix2FFTPlan(n int) (*radix2FFTPlan, error) {
	if !isPowerOfTwo(n) || n < 2 {
		return nil, fmt.Errorf("radix-2 FFT length %d must be a power of 2 >= 2", n)
	}
	bits := 0
	for (1 << bits) < n {
		bits++
	}
	bitRev := make([]int, n)
	for i := 0; i < n; i++ {
		r := 0
		for b := 0; b < bits; b++ {
			if (i>>b)&1 != 0 {
				r |= 1 << (bits - 1 - b)
			}
		}
		bitRev[i] = r
	}
	half := n / 2
	twRe := make([]float64, half)
	twIm := make([]float64, half)
	for k := 0; k < half; k++ {
		ang := -2.0 * math.Pi * float64(k) / float64(n)
		twRe[k] = math.Cos(ang)
		twIm[k] = math.Sin(ang)
	}
	return &radix2FFTPlan{n: n, bitRev: bitRev, twRe: twRe, twIm: twIm}, nil
}

// powerSpectrum computes the one-sided (n/2 + 1)-bin power spectrum Re(X[k])^2 + Im(X[k])^2
// for a real-valued input frame x of length n, using caller-supplied scratch buffers re, im.
func (p *radix2FFTPlan) powerSpectrum(x, re, im, powerOut []float64) {
	n := p.n
	for i := 0; i < n; i++ {
		re[i] = x[p.bitRev[i]]
		im[i] = 0
	}
	for size := 2; size <= n; size <<= 1 {
		half := size >> 1
		step := n / size
		for start := 0; start < n; start += size {
			for k := 0; k < half; k++ {
				twIdx := k * step
				wR, wI := p.twRe[twIdx], p.twIm[twIdx]
				idx0 := start + k
				idx1 := idx0 + half
				bR := re[idx1]*wR - im[idx1]*wI
				bI := re[idx1]*wI + im[idx1]*wR
				aR, aI := re[idx0], im[idx0]
				re[idx0], im[idx0] = aR+bR, aI+bI
				re[idx1], im[idx1] = aR-bR, aI-bI
			}
		}
	}
	nFreqs := n/2 + 1
	for k := 0; k < nFreqs; k++ {
		r, iv := re[k], im[k]
		powerOut[k] = r*r + iv*iv
	}
}

// SubsampledEncLen computes the exact FastConformer dw_striding 8x subsampling valid
// encoder frame length from validMelLen: 3 stages of 3x3 stride-2 pad-1 convolution
// (L -> (L - 1)/2 + 1 applied 3 times, clamped to [0, tEnc]).
func SubsampledEncLen(validMelLen, tEnc int) int {
	if validMelLen <= 0 || tEnc <= 0 {
		return 0
	}
	l := validMelLen
	for i := 0; i < 3; i++ {
		l = (l-1)/2 + 1
	}
	if l > tEnc {
		l = tEnc
	}
	return l
}

type melSpan struct {
	start int
	end   int
}

// MelPlan caches precomputed Slaney filterbank weights, sparse frequency spans,
// radix-2 FFT twiddles, Hann window, and reusable scratch buffers for zero-recompute
// repeated Mel feature extraction. Not safe for concurrent use without external locking.
type MelPlan struct {
	cfg       MelConfig
	nFreqs    int
	winOffset int
	filters   []float64
	spans     []melSpan
	plan      *radix2FFTPlan
	win       []float64
	frameBuf  []float64
	reBuf     []float64
	imBuf     []float64
	power     []float64
	padded    []float64
	logMel    []float64
}

// NewMelPlan validates cfg and precomputes all static STFT and Slaney Mel tables once.
func NewMelPlan(cfg MelConfig) (*MelPlan, error) {
	if cfg.NumMelBins <= 0 {
		return nil, fmt.Errorf("num_mel_bins %d must be positive", cfg.NumMelBins)
	}
	if !isPowerOfTwo(cfg.NFFT) || cfg.NFFT < 2 {
		return nil, fmt.Errorf("n_fft %d must be a power of 2 >= 2", cfg.NFFT)
	}
	if cfg.WinLength <= 0 || cfg.WinLength > cfg.NFFT {
		return nil, fmt.Errorf("win_length %d must be in [1, %d]", cfg.WinLength, cfg.NFFT)
	}
	if cfg.HopLength <= 0 {
		return nil, fmt.Errorf("hop_length %d must be positive", cfg.HopLength)
	}
	if cfg.SampleRate <= 0 {
		return nil, fmt.Errorf("sample_rate %d must be positive", cfg.SampleRate)
	}
	if math.IsNaN(cfg.LogZeroGuard) || math.IsInf(cfg.LogZeroGuard, 0) || cfg.LogZeroGuard <= 0 {
		return nil, fmt.Errorf("log_zero_guard %v must be finite and positive", cfg.LogZeroGuard)
	}
	if math.IsNaN(cfg.NormEps) || math.IsInf(cfg.NormEps, 0) || cfg.NormEps <= 0 {
		return nil, fmt.Errorf("norm_eps %v must be finite and positive", cfg.NormEps)
	}

	filters, err := BuildSlaneyMelFilterbank(cfg.NumMelBins, cfg.NFFT, cfg.SampleRate)
	if err != nil {
		return nil, err
	}
	plan, err := newRadix2FFTPlan(cfg.NFFT)
	if err != nil {
		return nil, err
	}

	nFreqs := cfg.NFFT/2 + 1
	spans := make([]melSpan, cfg.NumMelBins)
	for m := 0; m < cfg.NumMelBins; m++ {
		row := filters[m*nFreqs : (m+1)*nFreqs]
		s, e := nFreqs, 0
		for k := 0; k < nFreqs; k++ {
			if row[k] != 0 {
				if k < s {
					s = k
				}
				e = k + 1
			}
		}
		if s < e {
			spans[m] = melSpan{start: s, end: e}
		}
	}

	winOffset := (cfg.NFFT - cfg.WinLength) / 2
	win := make([]float64, cfg.WinLength)
	if cfg.WinLength == 1 {
		win[0] = 1.0
	} else {
		denom := float64(cfg.WinLength - 1)
		for n := 0; n < cfg.WinLength; n++ {
			win[n] = 0.5 * (1.0 - math.Cos(2.0*math.Pi*float64(n)/denom))
		}
	}

	return &MelPlan{
		cfg:       cfg,
		nFreqs:    nFreqs,
		winOffset: winOffset,
		filters:   filters,
		spans:     spans,
		plan:      plan,
		win:       win,
		frameBuf:  make([]float64, cfg.NFFT),
		reBuf:     make([]float64, cfg.NFFT),
		imBuf:     make([]float64, cfg.NFFT),
		power:     make([]float64, nFreqs),
	}, nil
}

// Compute extracts the normalized [tMel, NumMelBins] NeMo Mel spectrogram using cached tables.
func (p *MelPlan) Compute(samples []float32, tMel int) (mel []float32, validMelLen int, err error) {
	if tMel <= 0 {
		return nil, 0, fmt.Errorf("tMel %d must be positive", tMel)
	}
	cfg := p.cfg
	out := make([]float32, tMel*cfg.NumMelBins)
	if len(samples) == 0 {
		return out, 0, nil
	}

	validMelLen = len(samples) / cfg.HopLength
	if validMelLen == 0 {
		return out, 0, nil
	}
	if validMelLen > tMel {
		validMelLen = tMel
	}

	pad := cfg.NFFT / 2
	maxNeededSamples := (validMelLen-1)*cfg.HopLength + cfg.NFFT - pad
	nSamp := len(samples)
	if maxNeededSamples < nSamp {
		nSamp = maxNeededSamples
	}
	needPadded := nSamp + cfg.NFFT
	if cap(p.padded) < needPadded {
		p.padded = make([]float64, needPadded)
	} else {
		p.padded = p.padded[:needPadded]
		clear(p.padded[:pad])
		clear(p.padded[pad+nSamp:])
	}
	padded := p.padded
	padded[pad] = float64(samples[0])
	if cfg.Preemphasis != 0 {
		pre := cfg.Preemphasis
		for i := 1; i < nSamp; i++ {
			padded[pad+i] = float64(samples[i]) - pre*float64(samples[i-1])
		}
	} else {
		for i := 1; i < nSamp; i++ {
			padded[pad+i] = float64(samples[i])
		}
	}

	needLogMel := validMelLen * cfg.NumMelBins
	if cap(p.logMel) < needLogMel {
		p.logMel = make([]float64, needLogMel)
	} else {
		p.logMel = p.logMel[:needLogMel]
	}
	logMel := p.logMel
	frameBuf := p.frameBuf
	reBuf := p.reBuf
	imBuf := p.imBuf
	power := p.power
	win := p.win
	winOffset := p.winOffset
	nFreqs := p.nFreqs
	filters := p.filters
	spans := p.spans

	for t := 0; t < validMelLen; t++ {
		base := t * cfg.HopLength
		clear(frameBuf)
		for n := 0; n < cfg.WinLength; n++ {
			frameBuf[winOffset+n] = padded[base+winOffset+n] * win[n]
		}
		p.plan.powerSpectrum(frameBuf, reBuf, imBuf, power)
		rowOut := logMel[t*cfg.NumMelBins:]
		for m := 0; m < cfg.NumMelBins; m++ {
			sp := spans[m]
			filt := filters[m*nFreqs:]
			var acc float64
			for k := sp.start; k < sp.end; k++ {
				acc += filt[k] * power[k]
			}
			rowOut[m] = math.Log(acc + cfg.LogZeroGuard)
		}
	}

	if validMelLen <= 1 {
		return out, validMelLen, nil
	}

	invT := 1.0 / float64(validMelLen)
	invTm1 := 1.0 / float64(validMelLen-1)
	for m := 0; m < cfg.NumMelBins; m++ {
		var sum float64
		for t := 0; t < validMelLen; t++ {
			sum += logMel[t*cfg.NumMelBins+m]
		}
		mean := sum * invT
		var sumSq float64
		for t := 0; t < validMelLen; t++ {
			d := logMel[t*cfg.NumMelBins+m] - mean
			sumSq += d * d
		}
		invStd := 1.0 / (math.Sqrt(sumSq*invTm1) + cfg.NormEps)
		for t := 0; t < validMelLen; t++ {
			out[t*cfg.NumMelBins+m] = float32((logMel[t*cfg.NumMelBins+m] - mean) * invStd)
		}
	}
	return out, validMelLen, nil
}

// ComputeNeMoMelFeatures computes the NeMo FilterbankFeatures 128-Mel spectrogram of shape
// [tMel, cfg.NumMelBins] (row-major float32) from 16 kHz mono float32 audio samples, along
// with validMelLen (the number of valid unpadded Mel frames, capped at tMel):
//
//  1. Preemphasis: y[0] = x[0], y[t] = x[t] - preemph * x[t-1]
//  2. Center zero-padding: pad n_fft/2 on both sides (pad_mode="constant")
//  3. Symmetric Hann(win_length) (periodic=false), centered in n_fft radix-2 FFT
//  4. Power spectrum re^2 + im^2 (n_fft/2 + 1 bins)
//  5. Librosa Slaney Mel filterbank (htk=false, norm="slaney", fmin=0, fmax=sr/2)
//  6. Natural log ln(mel + log_zero_guard) (2^-24)
//  7. Per-feature mean & unbiased std (ddof=1, divisor T_valid-1) + norm_eps over valid frames
//  8. Zero-padded along time to tMel
func ComputeNeMoMelFeatures(samples []float32, cfg MelConfig, tMel int) (mel []float32, validMelLen int, err error) {
	if tMel <= 0 {
		return nil, 0, fmt.Errorf("tMel %d must be positive", tMel)
	}
	plan, err := NewMelPlan(cfg)
	if err != nil {
		return nil, 0, err
	}
	return plan.Compute(samples, tMel)
}
