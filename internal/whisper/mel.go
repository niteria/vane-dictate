package whisper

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
	WhisperSampleRate = 16000
	WhisperNFFT       = 400
	WhisperHopLength  = 160
	WhisperChunkSecs  = 30
	WhisperNSamples   = WhisperChunkSecs * WhisperSampleRate // 480,000
	WhisperNFrames    = WhisperNSamples / WhisperHopLength   // 3,000
	WhisperNFreqs     = WhisperNFFT/2 + 1                    // 201
)

// ReadWAV16kMono parses a 16-bit PCM (or WAVE_FORMAT_EXTENSIBLE PCM) 16 kHz RIFF/WAVE
// file, handling arbitrary auxiliary chunks (LIST, JUNK, fact, INFO, etc.). Multi-channel
// audio is averaged to mono; samples are normalized to [-1.0, 1.0) via int16 / 32768.0.
func ReadWAV16kMono(path string) ([]float32, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read wav %q: %w", path, err)
	}
	samples, err := ParseWAV16kMono(raw)
	if err != nil {
		return nil, fmt.Errorf("parse wav %q: %w", path, err)
	}
	return samples, nil
}

// ParseWAV16kMono parses raw RIFF/WAVE bytes into normalized 16 kHz mono float32 samples.
func ParseWAV16kMono(raw []byte) ([]float32, error) {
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
				// Tolerate streaming/truncated WAV headers where data chunk size is larger than EOF.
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

		// RIFF chunks are word-aligned (padded to even size).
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
	if sampleRate != WhisperSampleRate {
		return nil, fmt.Errorf("unsupported wav sample rate %d Hz (expected %d Hz)", sampleRate, WhisperSampleRate)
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

// PadOrTrimSamples pads (with zeros) or trims audio samples to targetLen (default 480,000 for 30s).
func PadOrTrimSamples(samples []float32, targetLen int) []float32 {
	out := make([]float32, targetLen)
	n := len(samples)
	if n > targetLen {
		n = targetLen
	}
	copy(out, samples[:n])
	return out
}

// slaneyHzToMel converts frequency in Hz to the Slaney Mel scale (matching librosa & OpenAI Whisper).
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

// slaneyMelToHz converts a Slaney Mel value back to frequency in Hz.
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

// BuildWhisperMelFilterbank constructs the Slaney-normalized triangular Mel filterbank
// matrix of shape [nMels, nFreqs] (row-major float64) matching librosa.filters.mel /
// OpenAI Whisper / HuggingFace WhisperFeatureExtractor.
func BuildWhisperMelFilterbank(nMels, nFFT, sampleRate int) ([]float64, error) {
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

// fft400Plan holds precomputed twiddle factors for an exact 400-point Cooley-Tukey
// mixed-radix FFT (400 = 16 * 25, with 16 = 2^4 and 25 = 5 * 5).
type fft400Plan struct {
	tw16Re   [8]float64
	tw16Im   [8]float64
	tw5Re    [5][5]float64
	tw5Im    [5][5]float64
	tw25Re   [25]float64 // W_25^(j1*k0) indexed by 5*j1 + k0
	tw25Im   [25]float64
	tw400Re  [400]float64 // W_400^(n1*k2) indexed by 25*n1 + k2
	tw400Im  [400]float64
	bitRev16 [16]int
}

func newFFT400Plan() *fft400Plan {
	p := &fft400Plan{
		bitRev16: [16]int{0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15},
	}
	for k := 0; k < 8; k++ {
		ang := -2.0 * math.Pi * float64(k) / 16.0
		p.tw16Re[k] = math.Cos(ang)
		p.tw16Im[k] = math.Sin(ang)
	}
	for j := 0; j < 5; j++ {
		for k := 0; k < 5; k++ {
			ang := -2.0 * math.Pi * float64(j*k) / 5.0
			p.tw5Re[j][k] = math.Cos(ang)
			p.tw5Im[j][k] = math.Sin(ang)
		}
	}
	for j1 := 0; j1 < 5; j1++ {
		for k0 := 0; k0 < 5; k0++ {
			ang := -2.0 * math.Pi * float64(j1*k0) / 25.0
			p.tw25Re[5*j1+k0] = math.Cos(ang)
			p.tw25Im[5*j1+k0] = math.Sin(ang)
		}
	}
	for n1 := 0; n1 < 16; n1++ {
		for k2 := 0; k2 < 25; k2++ {
			ang := -2.0 * math.Pi * float64(n1*k2) / 400.0
			p.tw400Re[25*n1+k2] = math.Cos(ang)
			p.tw400Im[25*n1+k2] = math.Sin(ang)
		}
	}
	return p
}

// fft16 computes a 16-point radix-2 DIF/DIT FFT in place on re/im.
func (p *fft400Plan) fft16(re, im *[16]float64) {
	var tRe, tIm [16]float64
	for i := 0; i < 16; i++ {
		j := p.bitRev16[i]
		tRe[i] = re[j]
		tIm[i] = im[j]
	}
	// Stage 1: size 2
	for i := 0; i < 16; i += 2 {
		aR, aI := tRe[i], tIm[i]
		bR, bI := tRe[i+1], tIm[i+1]
		tRe[i], tIm[i] = aR+bR, aI+bI
		tRe[i+1], tIm[i+1] = aR-bR, aI-bI
	}
	// Stage 2: size 4 (twiddle W_4^1 = -i)
	for i := 0; i < 16; i += 4 {
		aR, aI := tRe[i], tIm[i]
		bR, bI := tRe[i+2], tIm[i+2]
		tRe[i], tIm[i] = aR+bR, aI+bI
		tRe[i+2], tIm[i+2] = aR-bR, aI-bI

		cR, cI := tRe[i+1], tIm[i+1]
		dR, dI := tIm[i+3], -tRe[i+3] // * (-i)
		tRe[i+1], tIm[i+1] = cR+dR, cI+dI
		tRe[i+3], tIm[i+3] = cR-dR, cI-dI
	}
	// Stage 3: size 8
	for i := 0; i < 16; i += 8 {
		for k := 0; k < 4; k++ {
			wR, wI := p.tw16Re[2*k], p.tw16Im[2*k]
			bR := tRe[i+k+4]*wR - tIm[i+k+4]*wI
			bI := tRe[i+k+4]*wI + tIm[i+k+4]*wR
			aR, aI := tRe[i+k], tIm[i+k]
			tRe[i+k], tIm[i+k] = aR+bR, aI+bI
			tRe[i+k+4], tIm[i+k+4] = aR-bR, aI-bI
		}
	}
	// Stage 4: size 16
	for k := 0; k < 8; k++ {
		wR, wI := p.tw16Re[k], p.tw16Im[k]
		bR := tRe[k+8]*wR - tIm[k+8]*wI
		bI := tRe[k+8]*wI + tIm[k+8]*wR
		aR, aI := tRe[k], tIm[k]
		re[k], im[k] = aR+bR, aI+bI
		re[k+8], im[k+8] = aR-bR, aI-bI
	}
}

// fft25Real computes a 25-point DFT of 25 real values spaced by stride=16 starting at x[offset],
// using 5x5 Cooley-Tukey decomposition.
func (p *fft400Plan) fft25Real(x []float64, offset int, outRe, outIm *[25]float64) {
	// Index m = 5*j0 + j1 (j0 in 0..4, j1 in 0..4) -> x[offset + 16*m]
	// Step 1: for each j1 in 0..4, 5-point DFT over j0 -> g[j1][k0]
	var gRe, gIm [5][5]float64
	for j1 := 0; j1 < 5; j1++ {
		var r [5]float64
		for j0 := 0; j0 < 5; j0++ {
			r[j0] = x[offset+16*(5*j0+j1)]
		}
		for k0 := 0; k0 < 5; k0++ {
			var sR, sI float64
			for j0 := 0; j0 < 5; j0++ {
				sR += r[j0] * p.tw5Re[j0][k0]
				sI += r[j0] * p.tw5Im[j0][k0]
			}
			// Multiply by twiddle W_25^(j1*k0)
			twR, twI := p.tw25Re[5*j1+k0], p.tw25Im[5*j1+k0]
			gRe[j1][k0] = sR*twR - sI*twI
			gIm[j1][k0] = sR*twI + sI*twR
		}
	}
	// Step 2: for each k0 in 0..4, 5-point DFT over j1 -> out[k0 + 5*k1]
	for k0 := 0; k0 < 5; k0++ {
		for k1 := 0; k1 < 5; k1++ {
			var sR, sI float64
			for j1 := 0; j1 < 5; j1++ {
				wR, wI := p.tw5Re[j1][k1], p.tw5Im[j1][k1]
				vR, vI := gRe[j1][k0], gIm[j1][k0]
				sR += vR*wR - vI*wI
				sI += vR*wI + vI*wR
			}
			outRe[k0+5*k1] = sR
			outIm[k0+5*k1] = sI
		}
	}
}

// powerSpectrum400 computes the 201-bin one-sided power spectrum |DFT(x)|^2 for real x[0:400].
func (p *fft400Plan) powerSpectrum400(x []float64, powerOut []float64) {
	// N = 400 = N1 * N2 with N1 = 16, N2 = 25.
	// Write n = 16*n2 + n1 (n1 in 0..15, n2 in 0..24)
	// and   k = 25*k1 + k2 (k1 in 0..15, k2 in 0..24).
	// X[k] = sum_{n1=0}^{15} W_16^(n1*k1) * (W_400^(n1*k2) * sum_{n2=0}^{24} x[16*n2+n1] * W_25^(n2*k2))
	var midRe, midIm [16][25]float64
	for n1 := 0; n1 < 16; n1++ {
		p.fft25Real(x, n1, &midRe[n1], &midIm[n1])
		for k2 := 0; k2 < 25; k2++ {
			twR, twI := p.tw400Re[25*n1+k2], p.tw400Im[25*n1+k2]
			vR, vI := midRe[n1][k2], midIm[n1][k2]
			midRe[n1][k2] = vR*twR - vI*twI
			midIm[n1][k2] = vR*twI + vI*twR
		}
	}

	var colRe, colIm [16]float64
	for k2 := 0; k2 < 25; k2++ {
		for n1 := 0; n1 < 16; n1++ {
			colRe[n1] = midRe[n1][k2]
			colIm[n1] = midIm[n1][k2]
		}
		p.fft16(&colRe, &colIm)
		for k1 := 0; k1 < 16; k1++ {
			k := 25*k1 + k2
			if k < WhisperNFreqs {
				r, im := colRe[k1], colIm[k1]
				powerOut[k] = r*r + im*im
			}
		}
	}
}

// ComputeWhisperLogMel computes the OpenAI Whisper / HuggingFace WhisperFeatureExtractor
// log-Mel spectrogram of shape [nMels, 3000] (row-major float32) from 16 kHz mono float32
// audio samples (automatically padded or trimmed to 30 seconds = 480,000 samples).
func ComputeWhisperLogMel(samples []float32, nMels int) ([]float32, error) {
	if nMels <= 0 {
		return nil, fmt.Errorf("nMels %d must be positive", nMels)
	}

	filters, err := BuildWhisperMelFilterbank(nMels, WhisperNFFT, WhisperSampleRate)
	if err != nil {
		return nil, err
	}

	// Compact sparse bin ranges per mel filter for fast projection.
	type melSpan struct {
		start int
		end   int
	}
	spans := make([]melSpan, nMels)
	for m := 0; m < nMels; m++ {
		row := filters[m*WhisperNFreqs : (m+1)*WhisperNFreqs]
		s, e := WhisperNFreqs, 0
		for k := 0; k < WhisperNFreqs; k++ {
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

	// Pad or trim to 480,000 samples, then reflect-pad by n_fft/2 = 200 on both sides.
	audio := PadOrTrimSamples(samples, WhisperNSamples)
	const pad = WhisperNFFT / 2
	padded := make([]float64, WhisperNSamples+2*pad)
	for i := 0; i < pad; i++ {
		padded[i] = float64(audio[pad-i])
	}
	for i := 0; i < WhisperNSamples; i++ {
		padded[pad+i] = float64(audio[i])
	}
	for i := 0; i < pad; i++ {
		padded[pad+WhisperNSamples+i] = float64(audio[WhisperNSamples-2-i])
	}

	// Periodic Hann window matching torch.hann_window(400).
	var window [WhisperNFFT]float64
	for n := 0; n < WhisperNFFT; n++ {
		window[n] = 0.5 * (1.0 - math.Cos(2.0*math.Pi*float64(n)/float64(WhisperNFFT)))
	}

	plan := newFFT400Plan()
	frameBuf := make([]float64, WhisperNFFT)
	power := make([]float64, WhisperNFreqs)
	logSpec := make([]float64, nMels*WhisperNFrames)
	maxVal := math.Inf(-1)

	for t := 0; t < WhisperNFrames; t++ {
		base := t * WhisperHopLength
		for n := 0; n < WhisperNFFT; n++ {
			frameBuf[n] = padded[base+n] * window[n]
		}
		plan.powerSpectrum400(frameBuf, power)
		for m := 0; m < nMels; m++ {
			sp := spans[m]
			row := filters[m*WhisperNFreqs:]
			var acc float64
			for k := sp.start; k < sp.end; k++ {
				acc += row[k] * power[k]
			}
			if acc < 1e-10 {
				acc = 1e-10
			}
			lv := math.Log10(acc)
			logSpec[m*WhisperNFrames+t] = lv
			if lv > maxVal {
				maxVal = lv
			}
		}
	}

	floorVal := maxVal - 8.0
	out := make([]float32, nMels*WhisperNFrames)
	for i, v := range logSpec {
		if v < floorVal {
			v = floorVal
		}
		out[i] = float32((v + 4.0) / 4.0)
	}
	return out, nil
}
