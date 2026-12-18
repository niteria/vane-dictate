package whisper

import (
	"bytes"
	"encoding/binary"
	"math"
	"testing"
)

func buildTestWAV(t *testing.T, sampleRate uint32, numChannels, bitsPerSample uint16, samples []int16, extraChunks bool) []byte {
	t.Helper()
	var body bytes.Buffer
	if extraChunks {
		// Odd-sized JUNK chunk to verify RIFF word-alignment padding.
		body.WriteString("JUNK")
		_ = binary.Write(&body, binary.LittleEndian, uint32(5))
		body.Write([]byte("hello"))
		body.WriteByte(0) // pad byte

		// LIST chunk with INFO metadata.
		body.WriteString("LIST")
		_ = binary.Write(&body, binary.LittleEndian, uint32(8))
		body.WriteString("INFOtest")
	}

	// fmt chunk (16 bytes standard PCM)
	body.WriteString("fmt ")
	_ = binary.Write(&body, binary.LittleEndian, uint32(16))
	_ = binary.Write(&body, binary.LittleEndian, uint16(1)) // PCM
	_ = binary.Write(&body, binary.LittleEndian, numChannels)
	_ = binary.Write(&body, binary.LittleEndian, sampleRate)
	byteRate := sampleRate * uint32(numChannels) * uint32(bitsPerSample/8)
	blockAlign := numChannels * (bitsPerSample / 8)
	_ = binary.Write(&body, binary.LittleEndian, byteRate)
	_ = binary.Write(&body, binary.LittleEndian, blockAlign)
	_ = binary.Write(&body, binary.LittleEndian, bitsPerSample)

	if extraChunks {
		body.WriteString("fact")
		_ = binary.Write(&body, binary.LittleEndian, uint32(4))
		_ = binary.Write(&body, binary.LittleEndian, uint32(len(samples)))
	}

	// data chunk
	body.WriteString("data")
	_ = binary.Write(&body, binary.LittleEndian, uint32(len(samples)*2))
	for _, s := range samples {
		_ = binary.Write(&body, binary.LittleEndian, s)
	}

	var out bytes.Buffer
	out.WriteString("RIFF")
	_ = binary.Write(&out, binary.LittleEndian, uint32(4+body.Len()))
	out.WriteString("WAVE")
	out.Write(body.Bytes())
	return out.Bytes()
}

func TestParseWAV16kMonoAndStereo(t *testing.T) {
	pcm := []int16{0, 16384, -16384, 32767, -32768}
	raw := buildTestWAV(t, 16000, 1, 16, pcm, true)
	got, err := ParseWAV16kMono(raw)
	if err != nil {
		t.Fatalf("ParseWAV16kMono failed: %v", err)
	}
	if len(got) != len(pcm) {
		t.Fatalf("len=%d, want %d", len(got), len(pcm))
	}
	for i, s := range pcm {
		want := float32(s) / 32768.0
		if math.Abs(float64(got[i]-want)) > 1e-7 {
			t.Fatalf("sample[%d]=%v, want %v", i, got[i], want)
		}
	}

	// Stereo downmix (average of L and R)
	stereo := []int16{16384, -16384, 32768 - 1, 1}
	rawStereo := buildTestWAV(t, 16000, 2, 16, stereo, false)
	gotStereo, err := ParseWAV16kMono(rawStereo)
	if err != nil {
		t.Fatalf("ParseWAV16kMono stereo failed: %v", err)
	}
	if len(gotStereo) != 2 {
		t.Fatalf("stereo downmix len=%d, want 2", len(gotStereo))
	}
	if math.Abs(float64(gotStereo[0]-0.0)) > 1e-7 {
		t.Fatalf("stereo[0]=%v, want 0", gotStereo[0])
	}
	want1 := float32((32767.0 + 1.0) / (2.0 * 32768.0))
	if math.Abs(float64(gotStereo[1]-want1)) > 1e-7 {
		t.Fatalf("stereo[1]=%v, want %v", gotStereo[1], want1)
	}
}

func TestParseWAVRejectsInvalid(t *testing.T) {
	if _, err := ParseWAV16kMono([]byte("not a wav")); err == nil {
		t.Fatal("expected error for invalid header")
	}
	raw44k := buildTestWAV(t, 44100, 1, 16, []int16{1, 2}, false)
	if _, err := ParseWAV16kMono(raw44k); err == nil {
		t.Fatal("expected error for 44.1 kHz WAV")
	}
	raw8bit := buildTestWAV(t, 16000, 1, 8, []int16{1, 2}, false)
	if _, err := ParseWAV16kMono(raw8bit); err == nil {
		t.Fatal("expected error for 8-bit WAV")
	}
	// 0 channels
	raw0ch := buildTestWAV(t, 16000, 0, 16, nil, false)
	if _, err := ParseWAV16kMono(raw0ch); err == nil {
		t.Fatal("expected error for 0 channels")
	}
	// IEEE float format (audioFormat = 3)
	rawFloat := buildTestWAV(t, 16000, 1, 16, []int16{1, 2}, false)
	binary.LittleEndian.PutUint16(rawFloat[20:22], 3)
	if _, err := ParseWAV16kMono(rawFloat); err == nil {
		t.Fatal("expected error for IEEE float format 3")
	}
	// Truncated non-data chunk (JUNK declares 100 bytes with only 4 available)
	var trunc bytes.Buffer
	trunc.WriteString("RIFF")
	_ = binary.Write(&trunc, binary.LittleEndian, uint32(16))
	trunc.WriteString("WAVE")
	trunc.WriteString("JUNK")
	_ = binary.Write(&trunc, binary.LittleEndian, uint32(100))
	trunc.Write([]byte{1, 2, 3, 4})
	if _, err := ParseWAV16kMono(trunc.Bytes()); err == nil {
		t.Fatal("expected error for truncated non-data chunk")
	}
}

func TestParseWAVEdgeCasesStreamingAndExtensible(t *testing.T) {
	// 1. Empty 0-sample WAV succeeds with 0 samples.
	rawEmpty := buildTestWAV(t, 16000, 1, 16, nil, false)
	gotEmpty, err := ParseWAV16kMono(rawEmpty)
	if err != nil {
		t.Fatalf("empty WAV failed: %v", err)
	}
	if len(gotEmpty) != 0 {
		t.Fatalf("empty WAV len=%d, want 0", len(gotEmpty))
	}

	// 2. Streaming / oversized data chunk sizes (0xFFFFFFFF and odd 0x7FFFFFFF)
	// must never overflow signed int and must decode all available samples up to EOF.
	pcm := []int16{16384, -16384, 8192}
	for _, declaredSize := range []uint32{0xFFFFFFFF, 0x7FFFFFFF} {
		raw := buildTestWAV(t, 16000, 1, 16, pcm, false)
		dataOff := bytes.Index(raw, []byte("data"))
		if dataOff < 0 {
			t.Fatal("missing data chunk")
		}
		binary.LittleEndian.PutUint32(raw[dataOff+4:dataOff+8], declaredSize)
		got, err := ParseWAV16kMono(raw)
		if err != nil {
			t.Fatalf("streaming WAV (0x%08x) failed: %v", declaredSize, err)
		}
		if len(got) != len(pcm) {
			t.Fatalf("streaming WAV (0x%08x) len=%d, want %d", declaredSize, len(got), len(pcm))
		}
		for i, s := range pcm {
			want := float32(s) / 32768.0
			if math.Abs(float64(got[i]-want)) > 1e-7 {
				t.Fatalf("streaming WAV (0x%08x) sample[%d]=%v, want %v", declaredSize, i, got[i], want)
			}
		}
	}

	// 3. WAVE_FORMAT_EXTENSIBLE with full 16-byte KSDATAFORMAT_SUBTYPE_PCM GUID succeeds,
	// while a corrupted tail byte or IEEE float GUID is rejected.
	buildExtensible := func(guid [16]byte) []byte {
		var body bytes.Buffer
		body.WriteString("fmt ")
		_ = binary.Write(&body, binary.LittleEndian, uint32(40))
		_ = binary.Write(&body, binary.LittleEndian, uint16(0xFFFE)) // WAVE_FORMAT_EXTENSIBLE
		_ = binary.Write(&body, binary.LittleEndian, uint16(1))      // mono
		_ = binary.Write(&body, binary.LittleEndian, uint32(16000))  // 16 kHz
		_ = binary.Write(&body, binary.LittleEndian, uint32(32000))  // byteRate
		_ = binary.Write(&body, binary.LittleEndian, uint16(2))      // blockAlign
		_ = binary.Write(&body, binary.LittleEndian, uint16(16))     // bitsPerSample
		_ = binary.Write(&body, binary.LittleEndian, uint16(22))     // cbSize
		_ = binary.Write(&body, binary.LittleEndian, uint16(16))     // validBitsPerSample
		_ = binary.Write(&body, binary.LittleEndian, uint32(4))      // channelMask
		body.Write(guid[:])
		body.WriteString("data")
		_ = binary.Write(&body, binary.LittleEndian, uint32(len(pcm)*2))
		for _, s := range pcm {
			_ = binary.Write(&body, binary.LittleEndian, s)
		}
		var out bytes.Buffer
		out.WriteString("RIFF")
		_ = binary.Write(&out, binary.LittleEndian, uint32(4+body.Len()))
		out.WriteString("WAVE")
		out.Write(body.Bytes())
		return out.Bytes()
	}

	gotExt, err := ParseWAV16kMono(buildExtensible(ksDataFormatSubtypePCM))
	if err != nil {
		t.Fatalf("valid WAVE_FORMAT_EXTENSIBLE failed: %v", err)
	}
	if len(gotExt) != len(pcm) {
		t.Fatalf("valid WAVE_FORMAT_EXTENSIBLE len=%d, want %d", len(gotExt), len(pcm))
	}

	badTailGUID := ksDataFormatSubtypePCM
	badTailGUID[15] ^= 0xFF
	if _, err := ParseWAV16kMono(buildExtensible(badTailGUID)); err == nil {
		t.Fatal("expected error for WAVE_FORMAT_EXTENSIBLE with corrupted GUID tail")
	}

	floatGUID := ksDataFormatSubtypePCM
	floatGUID[0] = 0x03 // KSDATAFORMAT_SUBTYPE_IEEE_FLOAT
	if _, err := ParseWAV16kMono(buildExtensible(floatGUID)); err == nil {
		t.Fatal("expected error for WAVE_FORMAT_EXTENSIBLE IEEE float GUID")
	}
}

func TestComputeWhisperLogMelEdgeCases(t *testing.T) {
	// 1. 0 samples (all-zero silence) -> exact finite -1.5 everywhere:
	// log10(1e-10) = -10.0, (-10.0 + 4.0) / 4.0 = -1.5.
	silMel, err := ComputeWhisperLogMel(nil, 80)
	if err != nil {
		t.Fatalf("ComputeWhisperLogMel(nil) failed: %v", err)
	}
	if len(silMel) != 80*WhisperNFrames {
		t.Fatalf("silence mel len=%d, want %d", len(silMel), 80*WhisperNFrames)
	}
	for i, v := range silMel {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || math.Abs(float64(v+1.5)) > 1e-6 {
			t.Fatalf("silence mel[%d]=%v, want -1.5", i, v)
		}
	}

	// 2. Short audio (< 200 samples, exercising reflect padding near boundaries).
	short := make([]float32, 50)
	for i := range short {
		short[i] = float32(0.25 * math.Sin(2.0*math.Pi*440.0*float64(i)/float64(WhisperSampleRate)))
	}
	shortMel, err := ComputeWhisperLogMel(short, 80)
	if err != nil {
		t.Fatalf("ComputeWhisperLogMel(50 samples) failed: %v", err)
	}
	if len(shortMel) != 80*WhisperNFrames {
		t.Fatalf("short mel len=%d, want %d", len(shortMel), 80*WhisperNFrames)
	}
	for i, v := range shortMel {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("short mel[%d] non-finite: %v", i, v)
		}
	}

	// 3. Long audio (> 480,000 samples) trims identically to the first 480,000 samples.
	long := make([]float32, WhisperNSamples+20000)
	for i := range long {
		if i < 4000 {
			long[i] = float32(0.4 * math.Sin(2.0*math.Pi*880.0*float64(i)/float64(WhisperSampleRate)))
		} else if i >= WhisperNSamples {
			long[i] = 0.9 // must be trimmed away
		}
	}
	longMel, err := ComputeWhisperLogMel(long, 80)
	if err != nil {
		t.Fatalf("ComputeWhisperLogMel(long) failed: %v", err)
	}
	trimMel, err := ComputeWhisperLogMel(long[:WhisperNSamples], 80)
	if err != nil {
		t.Fatalf("ComputeWhisperLogMel(trimmed) failed: %v", err)
	}
	for i := range longMel {
		if longMel[i] != trimMel[i] {
			t.Fatalf("long vs trimmed mel[%d]: %v != %v", i, longMel[i], trimMel[i])
		}
	}
}

func TestFFT400MatchesDirectDFT(t *testing.T) {
	plan := newFFT400Plan()
	x := make([]float64, WhisperNFFT)
	for n := 0; n < WhisperNFFT; n++ {
		x[n] = math.Sin(2.0*math.Pi*13.0*float64(n)/float64(WhisperNFFT)) +
			0.4*math.Cos(2.0*math.Pi*71.5*float64(n)/float64(WhisperNFFT)) -
			0.25*float64(n%7-3)/3.0
	}
	got := make([]float64, WhisperNFreqs)
	plan.powerSpectrum400(x, got)

	maxErr := 0.0
	for k := 0; k < WhisperNFreqs; k++ {
		var re, im float64
		for n := 0; n < WhisperNFFT; n++ {
			ang := -2.0 * math.Pi * float64(k*n) / float64(WhisperNFFT)
			re += x[n] * math.Cos(ang)
			im += x[n] * math.Sin(ang)
		}
		want := re*re + im*im
		diff := math.Abs(got[k] - want)
		if diff > maxErr {
			maxErr = diff
		}
	}
	if maxErr > 1e-9 {
		t.Fatalf("FFT400 power spectrum max diff vs direct DFT = %e (want <= 1e-9)", maxErr)
	}
}

func TestBuildWhisperMelFilterbank80And128(t *testing.T) {
	for _, nMels := range []int{80, 128} {
		fb, err := BuildWhisperMelFilterbank(nMels, WhisperNFFT, WhisperSampleRate)
		if err != nil {
			t.Fatalf("BuildWhisperMelFilterbank(%d) failed: %v", nMels, err)
		}
		if len(fb) != nMels*WhisperNFreqs {
			t.Fatalf("nMels=%d len=%d, want %d", nMels, len(fb), nMels*WhisperNFreqs)
		}
		for m := 0; m < nMels; m++ {
			var rowSum float64
			for k := 0; k < WhisperNFreqs; k++ {
				v := fb[m*WhisperNFreqs+k]
				if v < 0 || math.IsNaN(v) || math.IsInf(v, 0) {
					t.Fatalf("nMels=%d bin (%d,%d) invalid weight %v", nMels, m, k, v)
				}
				rowSum += v
			}
			if rowSum <= 0 {
				t.Fatalf("nMels=%d mel row %d has zero weight sum", nMels, m)
			}
		}
	}
}

func TestComputeWhisperLogMelMatchesDirectReference(t *testing.T) {
	// Generate a 1.5s multi-tone + chirp synthetic audio signal and verify
	// ComputeWhisperLogMel matches a straightforward direct DFT reference to < 1e-5.
	nSamples := 24000
	samples := make([]float32, nSamples)
	for i := 0; i < nSamples; i++ {
		ts := float64(i) / float64(WhisperSampleRate)
		samples[i] = float32(0.5*math.Sin(2.0*math.Pi*440.0*ts) +
			0.3*math.Sin(2.0*math.Pi*1760.0*ts) +
			0.15*math.Cos(2.0*math.Pi*(300.0+600.0*ts)*ts))
	}

	got, err := ComputeWhisperLogMel(samples, 80)
	if err != nil {
		t.Fatalf("ComputeWhisperLogMel failed: %v", err)
	}
	if len(got) != 80*WhisperNFrames {
		t.Fatalf("mel len=%d, want %d", len(got), 80*WhisperNFrames)
	}

	// Verify exact dynamic range normalization bounds:
	// After max(x, global_max - 8.0) and (x + 4.0) / 4.0, max - min <= 2.0.
	minV, maxV := float32(math.Inf(1)), float32(math.Inf(-1))
	for _, v := range got {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("non-finite log-mel value: %v", v)
		}
		if v < minV {
			minV = v
		}
		if v > maxV {
			maxV = v
		}
	}
	if diff := float64(maxV - minV); diff > 2.0+1e-5 {
		t.Fatalf("log-mel dynamic range %v exceeds 2.0 (min=%v max=%v)", diff, minV, maxV)
	}

	// Spot-check frame 0, frame 50, and frame 149 against direct O(N^2) DFT.
	fb, _ := BuildWhisperMelFilterbank(80, WhisperNFFT, WhisperSampleRate)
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
	globalMaxLog10 := float64(maxV)*4.0 - 4.0
	for _, frameIdx := range []int{0, 50, 149} {
		power := make([]float64, WhisperNFreqs)
		for k := 0; k < WhisperNFreqs; k++ {
			var re, im float64
			for n := 0; n < WhisperNFFT; n++ {
				w := 0.5 * (1.0 - math.Cos(2.0*math.Pi*float64(n)/float64(WhisperNFFT)))
				xn := padded[frameIdx*WhisperHopLength+n] * w
				ang := -2.0 * math.Pi * float64(k*n) / float64(WhisperNFFT)
				re += xn * math.Cos(ang)
				im += xn * math.Sin(ang)
			}
			power[k] = re*re + im*im
		}
		for m := 0; m < 80; m++ {
			var acc float64
			for k := 0; k < WhisperNFreqs; k++ {
				acc += fb[m*WhisperNFreqs+k] * power[k]
			}
			if acc < 1e-10 {
				acc = 1e-10
			}
			lv := math.Log10(acc)
			if lv < globalMaxLog10-8.0 {
				lv = globalMaxLog10 - 8.0
			}
			want := float32((lv + 4.0) / 4.0)
			if d := math.Abs(float64(got[m*WhisperNFrames+frameIdx] - want)); d > 1e-5 {
				t.Fatalf("frame %d mel %d: got %v, want %v (diff=%e)", frameIdx, m, got[m*WhisperNFrames+frameIdx], want, d)
			}
		}
	}
}

func TestComputeWhisperLogMel128MatchesDirectReference(t *testing.T) {
	// 1. Silence (0 samples) with 128 Mel bins (Whisper v3 / v3-turbo) -> exact -1.5 everywhere.
	silMel, err := ComputeWhisperLogMel(nil, 128)
	if err != nil {
		t.Fatalf("ComputeWhisperLogMel(nil, 128) failed: %v", err)
	}
	if len(silMel) != 128*WhisperNFrames {
		t.Fatalf("silence 128-mel len=%d, want %d", len(silMel), 128*WhisperNFrames)
	}
	for i, v := range silMel {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || math.Abs(float64(v+1.5)) > 1e-6 {
			t.Fatalf("silence 128-mel[%d]=%v, want -1.5", i, v)
		}
	}

	// 2. Multi-tone + chirp signal verified against direct O(N^2) DFT + Slaney 128-Mel reference.
	nSamples := 24000
	samples := make([]float32, nSamples)
	for i := 0; i < nSamples; i++ {
		ts := float64(i) / float64(WhisperSampleRate)
		samples[i] = float32(0.45*math.Sin(2.0*math.Pi*330.0*ts) +
			0.3*math.Sin(2.0*math.Pi*2640.0*ts) +
			0.2*math.Cos(2.0*math.Pi*(200.0+1200.0*ts)*ts))
	}

	got, err := ComputeWhisperLogMel(samples, 128)
	if err != nil {
		t.Fatalf("ComputeWhisperLogMel(128) failed: %v", err)
	}
	if len(got) != 128*WhisperNFrames {
		t.Fatalf("128-mel len=%d, want %d", len(got), 128*WhisperNFrames)
	}

	minV, maxV := float32(math.Inf(1)), float32(math.Inf(-1))
	for _, v := range got {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("non-finite 128-mel value: %v", v)
		}
		if v < minV {
			minV = v
		}
		if v > maxV {
			maxV = v
		}
	}
	if diff := float64(maxV - minV); diff > 2.0+1e-5 {
		t.Fatalf("128-mel dynamic range %v exceeds 2.0 (min=%v max=%v)", diff, minV, maxV)
	}

	fb, err := BuildWhisperMelFilterbank(128, WhisperNFFT, WhisperSampleRate)
	if err != nil {
		t.Fatalf("BuildWhisperMelFilterbank(128) failed: %v", err)
	}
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
	globalMaxLog10 := float64(maxV)*4.0 - 4.0
	for _, frameIdx := range []int{0, 50, 149} {
		power := make([]float64, WhisperNFreqs)
		for k := 0; k < WhisperNFreqs; k++ {
			var re, im float64
			for n := 0; n < WhisperNFFT; n++ {
				w := 0.5 * (1.0 - math.Cos(2.0*math.Pi*float64(n)/float64(WhisperNFFT)))
				xn := padded[frameIdx*WhisperHopLength+n] * w
				ang := -2.0 * math.Pi * float64(k*n) / float64(WhisperNFFT)
				re += xn * math.Cos(ang)
				im += xn * math.Sin(ang)
			}
			power[k] = re*re + im*im
		}
		for m := 0; m < 128; m++ {
			var acc float64
			for k := 0; k < WhisperNFreqs; k++ {
				acc += fb[m*WhisperNFreqs+k] * power[k]
			}
			if acc < 1e-10 {
				acc = 1e-10
			}
			lv := math.Log10(acc)
			if lv < globalMaxLog10-8.0 {
				lv = globalMaxLog10 - 8.0
			}
			want := float32((lv + 4.0) / 4.0)
			if d := math.Abs(float64(got[m*WhisperNFrames+frameIdx] - want)); d > 1e-5 {
				t.Fatalf("128-mel frame %d bin %d: got %v, want %v (diff=%e)", frameIdx, m, got[m*WhisperNFrames+frameIdx], want, d)
			}
		}
	}
}
