package parakeet

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func buildTestWAV(sampleRate uint32, numChannels, bitsPerSample uint16, pcm []byte, extraChunkID string, extraPayload []byte, extensible bool, badSubformat bool) []byte {
	var body bytes.Buffer

	if extraChunkID != "" {
		body.WriteString(extraChunkID)
		_ = binary.Write(&body, binary.LittleEndian, uint32(len(extraPayload)))
		body.Write(extraPayload)
		if len(extraPayload)&1 == 1 {
			body.WriteByte(0)
		}
	}

	var fmtBuf bytes.Buffer
	audioFormat := uint16(1)
	if extensible {
		audioFormat = 0xFFFE
	}
	blockAlign := numChannels * (bitsPerSample / 8)
	byteRate := sampleRate * uint32(blockAlign)
	_ = binary.Write(&fmtBuf, binary.LittleEndian, audioFormat)
	_ = binary.Write(&fmtBuf, binary.LittleEndian, numChannels)
	_ = binary.Write(&fmtBuf, binary.LittleEndian, sampleRate)
	_ = binary.Write(&fmtBuf, binary.LittleEndian, byteRate)
	_ = binary.Write(&fmtBuf, binary.LittleEndian, blockAlign)
	_ = binary.Write(&fmtBuf, binary.LittleEndian, bitsPerSample)
	if extensible {
		_ = binary.Write(&fmtBuf, binary.LittleEndian, uint16(22)) // cbSize
		_ = binary.Write(&fmtBuf, binary.LittleEndian, bitsPerSample)
		_ = binary.Write(&fmtBuf, binary.LittleEndian, uint32(0)) // channel mask
		guid := ksDataFormatSubtypePCM
		if badSubformat {
			guid[0] = 0x03 // IEEE float GUID
		}
		fmtBuf.Write(guid[:])
	}
	body.WriteString("fmt ")
	_ = binary.Write(&body, binary.LittleEndian, uint32(fmtBuf.Len()))
	body.Write(fmtBuf.Bytes())

	body.WriteString("data")
	_ = binary.Write(&body, binary.LittleEndian, uint32(len(pcm)))
	body.Write(pcm)

	var wav bytes.Buffer
	wav.WriteString("RIFF")
	_ = binary.Write(&wav, binary.LittleEndian, uint32(4+body.Len()))
	wav.WriteString("WAVE")
	wav.Write(body.Bytes())
	return wav.Bytes()
}

func TestParseWAV16kMonoAndStereoAndExtensible(t *testing.T) {
	// 1. Mono with odd-sized JUNK chunk (3 bytes + 1 RIFF pad byte).
	negHalf := int16(-16384)
	monoPCM := make([]byte, 6)
	binary.LittleEndian.PutUint16(monoPCM[0:], uint16(int16(16384)))
	binary.LittleEndian.PutUint16(monoPCM[2:], uint16(negHalf))
	binary.LittleEndian.PutUint16(monoPCM[4:], uint16(int16(0)))
	wavMono := buildTestWAV(16000, 1, 16, monoPCM, "JUNK", []byte{1, 2, 3}, false, false)

	got, err := ParseWAV16kMono(wavMono)
	if err != nil {
		t.Fatalf("ParseWAV16kMono mono failed: %v", err)
	}
	want := []float32{0.5, -0.5, 0.0}
	if len(got) != len(want) {
		t.Fatalf("mono len=%d != %d", len(got), len(want))
	}
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-6 {
			t.Fatalf("mono[%d]=%v != %v", i, got[i], want[i])
		}
	}

	// 2. Stereo averaged to mono + WAVE_FORMAT_EXTENSIBLE PCM.
	stereoPCM := make([]byte, 8)
	binary.LittleEndian.PutUint16(stereoPCM[0:], uint16(int16(16384))) // +0.5
	binary.LittleEndian.PutUint16(stereoPCM[2:], uint16(negHalf))      // -0.5 -> avg 0.0
	binary.LittleEndian.PutUint16(stereoPCM[4:], uint16(int16(32767)))
	binary.LittleEndian.PutUint16(stereoPCM[6:], uint16(int16(32767)))
	wavExt := buildTestWAV(16000, 2, 16, stereoPCM, "LIST", []byte("abcde"), true, false)

	gotExt, err := ParseWAV16kMono(wavExt)
	if err != nil {
		t.Fatalf("ParseWAV16kMono stereo extensible failed: %v", err)
	}
	if len(gotExt) != 2 || math.Abs(float64(gotExt[0])) > 1e-6 || math.Abs(float64(gotExt[1]-32767.0/32768.0)) > 1e-6 {
		t.Fatalf("unexpected stereo extensible samples: %v", gotExt)
	}

	// 3. Reject non-PCM extensible GUID, wrong sample rate, wrong bits, non-RIFF.
	badGUID := buildTestWAV(16000, 1, 16, monoPCM, "", nil, true, true)
	if _, err := ParseWAV16kMono(badGUID); err == nil {
		t.Fatal("expected error for non-PCM WAVE_FORMAT_EXTENSIBLE GUID")
	}
	badSR := buildTestWAV(8000, 1, 16, monoPCM, "", nil, false, false)
	if _, err := ParseWAV16kMono(badSR); err == nil {
		t.Fatal("expected error for 8 kHz WAV")
	}
	badBits := buildTestWAV(16000, 1, 24, monoPCM, "", nil, false, false)
	if _, err := ParseWAV16kMono(badBits); err == nil {
		t.Fatal("expected error for 24-bit WAV")
	}
	if _, err := ParseWAV16kMono([]byte("not a wav")); err == nil {
		t.Fatal("expected error for invalid header")
	}
}

func TestReadWAV16kMonoFileRoundTripAndErrors(t *testing.T) {
	dir := t.TempDir()

	negHalf := int16(-16384)
	pcm := make([]byte, 6)
	binary.LittleEndian.PutUint16(pcm[0:], uint16(int16(16384))) // +0.5
	binary.LittleEndian.PutUint16(pcm[2:], uint16(negHalf))      // -0.5
	binary.LittleEndian.PutUint16(pcm[4:], uint16(int16(8192)))  // +0.25
	wavBytes := buildTestWAV(16000, 1, 16, pcm, "", nil, false, false)

	wavPath := filepath.Join(dir, "sample.wav")
	if err := os.WriteFile(wavPath, wavBytes, 0o644); err != nil {
		t.Fatalf("write temp wav: %v", err)
	}

	got, err := ReadWAV16kMono(wavPath)
	if err != nil {
		t.Fatalf("ReadWAV16kMono(%q): %v", wavPath, err)
	}
	want := []float32{0.5, -0.5, 0.25}
	if len(got) != len(want) {
		t.Fatalf("ReadWAV16kMono len=%d != %d", len(got), len(want))
	}
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-6 {
			t.Fatalf("ReadWAV16kMono[%d]=%v != %v", i, got[i], want[i])
		}
	}

	// Nonexistent file must return an error.
	if _, err := ReadWAV16kMono(filepath.Join(dir, "does_not_exist.wav")); err == nil {
		t.Fatal("expected error for nonexistent WAV path")
	}

	// Corrupt file on disk must return a parse error.
	badPath := filepath.Join(dir, "corrupt.wav")
	if err := os.WriteFile(badPath, []byte("not a wav"), 0o644); err != nil {
		t.Fatalf("write corrupt wav: %v", err)
	}
	if _, err := ReadWAV16kMono(badPath); err == nil {
		t.Fatal("expected error for corrupt WAV file")
	}
}

func directPowerSpectrum(x []float64) []float64 {
	n := len(x)
	nFreqs := n/2 + 1
	out := make([]float64, nFreqs)
	twoPiOverN := -2.0 * math.Pi / float64(n)
	for k := 0; k < nFreqs; k++ {
		var re, im float64
		for i := 0; i < n; i++ {
			ang := twoPiOverN * float64(k*i)
			re += x[i] * math.Cos(ang)
			im += x[i] * math.Sin(ang)
		}
		out[k] = re*re + im*im
	}
	return out
}

func TestRadix2FFT512MatchesDirectDFT(t *testing.T) {
	const n = 512
	plan, err := newRadix2FFTPlan(n)
	if err != nil {
		t.Fatalf("newRadix2FFTPlan(%d): %v", n, err)
	}

	x := make([]float64, n)
	for i := 0; i < n; i++ {
		f := float64(i)
		x[i] = 0.7*math.Sin(2*math.Pi*13.0*f/n) + 0.3*math.Cos(2*math.Pi*71.5*f/n) - 0.15*math.Sin(0.01*f*f)
	}

	re := make([]float64, n)
	im := make([]float64, n)
	got := make([]float64, n/2+1)
	plan.powerSpectrum(x, re, im, got)
	want := directPowerSpectrum(x)

	var maxDiff float64
	for k := range want {
		d := math.Abs(got[k] - want[k])
		if d > maxDiff {
			maxDiff = d
		}
	}
	if maxDiff > 1e-10 {
		t.Fatalf("radix-2 512-pt FFT power spectrum max_abs=%g > 1e-10 vs direct O(N^2) DFT", maxDiff)
	}
}

func TestComputeNeMoMelFeaturesMatchesDirectDFTReference(t *testing.T) {
	cfg := DefaultMelConfig()
	const tMel = 24
	// 12 frames = 1920 samples (mix of tones + chirp).
	nSamples := 12 * cfg.HopLength
	samples := make([]float32, nSamples)
	for i := 0; i < nSamples; i++ {
		ts := float64(i) / float64(cfg.SampleRate)
		v := 0.4*math.Sin(2*math.Pi*440*ts) + 0.25*math.Cos(2*math.Pi*1700*ts) + 0.1*math.Sin(2*math.Pi*(300+800*ts)*ts)
		samples[i] = float32(v)
	}

	got, validLen, err := ComputeNeMoMelFeatures(samples, cfg, tMel)
	if err != nil {
		t.Fatalf("ComputeNeMoMelFeatures: %v", err)
	}
	if validLen != 12 {
		t.Fatalf("validLen=%d != 12", validLen)
	}

	// Independent direct O(N^2) DFT NeMo reference implementation.
	filters, err := BuildSlaneyMelFilterbank(cfg.NumMelBins, cfg.NFFT, cfg.SampleRate)
	if err != nil {
		t.Fatalf("BuildSlaneyMelFilterbank: %v", err)
	}
	pad := cfg.NFFT / 2
	padded := make([]float64, nSamples+cfg.NFFT)
	padded[pad] = float64(samples[0])
	for i := 1; i < nSamples; i++ {
		padded[pad+i] = float64(samples[i]) - cfg.Preemphasis*float64(samples[i-1])
	}
	winOff := (cfg.NFFT - cfg.WinLength) / 2
	win := make([]float64, cfg.WinLength)
	for n := 0; n < cfg.WinLength; n++ {
		win[n] = 0.5 * (1.0 - math.Cos(2.0*math.Pi*float64(n)/float64(cfg.WinLength-1)))
	}
	// Verify symmetric Hann endpoints (periodic=false).
	if win[0] != 0.0 || math.Abs(win[cfg.WinLength-1]) > 1e-15 {
		t.Fatalf("symmetric Hann endpoints not zero: w[0]=%g w[-1]=%g", win[0], win[cfg.WinLength-1])
	}

	nFreqs := cfg.NFFT/2 + 1
	logMel := make([]float64, validLen*cfg.NumMelBins)
	for f := 0; f < validLen; f++ {
		frame := make([]float64, cfg.NFFT)
		base := f * cfg.HopLength
		for n := 0; n < cfg.WinLength; n++ {
			frame[winOff+n] = padded[base+winOff+n] * win[n]
		}
		pw := directPowerSpectrum(frame)
		for m := 0; m < cfg.NumMelBins; m++ {
			var acc float64
			for k := 0; k < nFreqs; k++ {
				acc += filters[m*nFreqs+k] * pw[k]
			}
			logMel[f*cfg.NumMelBins+m] = math.Log(acc + cfg.LogZeroGuard)
		}
	}

	want := make([]float32, tMel*cfg.NumMelBins)
	for m := 0; m < cfg.NumMelBins; m++ {
		var sum float64
		for f := 0; f < validLen; f++ {
			sum += logMel[f*cfg.NumMelBins+m]
		}
		mean := sum / float64(validLen)
		var sq float64
		for f := 0; f < validLen; f++ {
			d := logMel[f*cfg.NumMelBins+m] - mean
			sq += d * d
		}
		std := math.Sqrt(sq/float64(validLen-1)) + cfg.NormEps
		for f := 0; f < validLen; f++ {
			want[f*cfg.NumMelBins+m] = float32((logMel[f*cfg.NumMelBins+m] - mean) / std)
		}
	}

	var maxDiff float64
	for i := range want {
		d := math.Abs(float64(got[i] - want[i]))
		if d > maxDiff {
			maxDiff = d
		}
	}
	if maxDiff > 1e-6 {
		t.Fatalf("NeMo 128-Mel max_abs=%g > 1e-6 vs direct DFT reference", maxDiff)
	}
	// Check padded tail frames are strictly zero.
	for f := validLen; f < tMel; f++ {
		for m := 0; m < cfg.NumMelBins; m++ {
			if got[f*cfg.NumMelBins+m] != 0 {
				t.Fatalf("non-zero padded mel[%d,%d]=%v", f, m, got[f*cfg.NumMelBins+m])
			}
		}
	}
}

func TestComputeNeMoMelEdgeCasesAndSubsamplingLen(t *testing.T) {
	cfg := DefaultMelConfig()

	// Empty audio.
	mel, valid, err := ComputeNeMoMelFeatures(nil, cfg, 16)
	if err != nil || valid != 0 || len(mel) != 16*128 {
		t.Fatalf("empty audio: valid=%d len=%d err=%v", valid, len(mel), err)
	}

	// Sub-hop audio (< 160 samples).
	mel, valid, err = ComputeNeMoMelFeatures(make([]float32, 80), cfg, 16)
	if err != nil || valid != 0 {
		t.Fatalf("sub-hop audio: valid=%d err=%v", valid, err)
	}

	// Single frame (ddof=1 denominator = 0 must not produce NaN/Inf).
	oneFrame := make([]float32, 160)
	oneFrame[10] = 0.5
	mel, valid, err = ComputeNeMoMelFeatures(oneFrame, cfg, 16)
	if err != nil || valid != 1 {
		t.Fatalf("single-frame audio: valid=%d err=%v", valid, err)
	}
	for i, v := range mel {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || v != 0 {
			t.Fatalf("single-frame mel[%d]=%v expected 0", i, v)
		}
	}

	// Clip longer than tMel caps validLen at tMel without out-of-bounds panic.
	longAudio := make([]float32, 40*cfg.HopLength)
	for i := range longAudio {
		longAudio[i] = float32(math.Sin(float64(i) * 0.1))
	}
	_, valid, err = ComputeNeMoMelFeatures(longAudio, cfg, 16)
	if err != nil || valid != 16 {
		t.Fatalf("long audio: valid=%d err=%v", valid, err)
	}

	// SubsampledEncLen formula verification.
	cases := [][3]int{
		{0, 160, 0},
		{1, 160, 1},
		{8, 160, 1},
		{9, 160, 2},
		{996, 160, 125},
		{1100, 160, 138},
		{1280, 160, 160},
		{2000, 160, 160},
	}
	for _, tc := range cases {
		if got := SubsampledEncLen(tc[0], tc[1]); got != tc[2] {
			t.Errorf("SubsampledEncLen(%d, %d) = %d, want %d", tc[0], tc[1], got, tc[2])
		}
	}
}
