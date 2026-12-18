package moonshine

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/aurora-silicon/vane/pkg/fp16"
)

func buildWAVBytes(sampleRate uint32, numChannels, bitsPerSample, audioFormat uint16, extraChunks [][2][]byte, pcm []byte) []byte {
	var body bytes.Buffer
	body.WriteString("WAVE")

	for _, ch := range extraChunks {
		body.Write(ch[0])
		var sz [4]byte
		binary.LittleEndian.PutUint32(sz[:], uint32(len(ch[1])))
		body.Write(sz[:])
		body.Write(ch[1])
		if len(ch[1])&1 == 1 {
			body.WriteByte(0)
		}
	}

	var fmtBuf bytes.Buffer
	_ = binary.Write(&fmtBuf, binary.LittleEndian, audioFormat)
	_ = binary.Write(&fmtBuf, binary.LittleEndian, numChannels)
	_ = binary.Write(&fmtBuf, binary.LittleEndian, sampleRate)
	byteRate := sampleRate * uint32(numChannels) * uint32(bitsPerSample/8)
	blockAlign := numChannels * (bitsPerSample / 8)
	_ = binary.Write(&fmtBuf, binary.LittleEndian, byteRate)
	_ = binary.Write(&fmtBuf, binary.LittleEndian, blockAlign)
	_ = binary.Write(&fmtBuf, binary.LittleEndian, bitsPerSample)
	if audioFormat == 0xFFFE {
		_ = binary.Write(&fmtBuf, binary.LittleEndian, uint16(22))
		_ = binary.Write(&fmtBuf, binary.LittleEndian, bitsPerSample)
		_ = binary.Write(&fmtBuf, binary.LittleEndian, uint32(0))
		fmtBuf.Write(ksDataFormatSubtypePCM[:])
	}
	body.WriteString("fmt ")
	var fmtSz [4]byte
	binary.LittleEndian.PutUint32(fmtSz[:], uint32(fmtBuf.Len()))
	body.Write(fmtSz[:])
	body.Write(fmtBuf.Bytes())

	body.WriteString("data")
	var dataSz [4]byte
	binary.LittleEndian.PutUint32(dataSz[:], uint32(len(pcm)))
	body.Write(dataSz[:])
	body.Write(pcm)

	var out bytes.Buffer
	out.WriteString("RIFF")
	var riffSz [4]byte
	binary.LittleEndian.PutUint32(riffSz[:], uint32(body.Len()))
	out.Write(riffSz[:])
	out.Write(body.Bytes())
	return out.Bytes()
}

func encodePCM16(vals []int16) []byte {
	b := make([]byte, len(vals)*2)
	for i, v := range vals {
		binary.LittleEndian.PutUint16(b[2*i:], uint16(v))
	}
	return b
}

func TestParseWAVMonoStereoExtensibleAndAuxChunks(t *testing.T) {
	// 1. Mono 16 kHz with odd-length JUNK and LIST chunks.
	monoIn := []int16{-32768, -16384, 0, 16384, 32767}
	extra := [][2][]byte{
		{[]byte("JUNK"), []byte{1, 2, 3}},       // odd length -> requires 1-byte pad
		{[]byte("LIST"), []byte("INFOhello!")},  // even length
		{[]byte("fact"), []byte{5, 0, 0, 0, 9}}, // another odd length
	}
	raw := buildWAVBytes(16000, 1, 16, 1, extra, encodePCM16(monoIn))
	samples, err := ParseWAV16kMono(raw)
	if err != nil {
		t.Fatalf("ParseWAV16kMono(mono): %v", err)
	}
	if len(samples) != len(monoIn) {
		t.Fatalf("len(samples) = %d, want %d", len(samples), len(monoIn))
	}
	wantMono := []float32{-1.0, -0.5, 0.0, 0.5, 32767.0 / 32768.0}
	for i, w := range wantMono {
		if math.Abs(float64(samples[i]-w)) > 1e-7 {
			t.Fatalf("sample[%d] = %v, want %v", i, samples[i], w)
		}
	}

	// 2. Stereo averaged to mono.
	stereoIn := []int16{16384, 0, -32768, 32768 - 2}
	rawStereo := buildWAVBytes(16000, 2, 16, 1, nil, encodePCM16(stereoIn))
	sStereo, err := ParseWAV16kMono(rawStereo)
	if err != nil {
		t.Fatalf("ParseWAV16kMono(stereo): %v", err)
	}
	if len(sStereo) != 2 {
		t.Fatalf("len(stereo) = %d, want 2", len(sStereo))
	}
	if math.Abs(float64(sStereo[0]-0.25)) > 1e-6 {
		t.Fatalf("stereo[0] = %v, want 0.25", sStereo[0])
	}
	want1 := float32((float64(-32768) + float64(32766)) / (2.0 * 32768.0))
	if math.Abs(float64(sStereo[1]-want1)) > 1e-6 {
		t.Fatalf("stereo[1] = %v, want %v", sStereo[1], want1)
	}

	// 3. WAVE_FORMAT_EXTENSIBLE PCM via ReadWAV16kMono from disk.
	rawExt := buildWAVBytes(16000, 1, 16, 0xFFFE, nil, encodePCM16([]int16{8192, -8192}))
	tmpWav := filepath.Join(t.TempDir(), "ext.wav")
	if err := os.WriteFile(tmpWav, rawExt, 0o644); err != nil {
		t.Fatalf("write wav: %v", err)
	}
	sExt, err := ReadWAV16kMono(tmpWav)
	if err != nil {
		t.Fatalf("ReadWAV16kMono(extensible): %v", err)
	}
	if len(sExt) != 2 || sExt[0] != 0.25 || sExt[1] != -0.25 {
		t.Fatalf("extensible samples = %v, want [0.25 -0.25]", sExt)
	}

	// 4. Truncated data chunk size (0xFFFFFFFF streaming header): uint64 arithmetic must NOT overflow or loop.
	rawStream := buildWAVBytes(16000, 1, 16, 1, nil, encodePCM16([]int16{16384, -16384}))
	dataIdx := bytes.Index(rawStream, []byte("data"))
	binary.LittleEndian.PutUint32(rawStream[dataIdx+4:dataIdx+8], 0xFFFFFFFF)
	sStream, err := ParseWAV16kMono(rawStream)
	if err != nil {
		t.Fatalf("ParseWAV16kMono(0xFFFFFFFF data size): %v", err)
	}
	if len(sStream) != 2 || sStream[0] != 0.5 || sStream[1] != -0.5 {
		t.Fatalf("streaming wav samples = %v, want [0.5 -0.5]", sStream)
	}
}

func TestParseWAVErrorHandling(t *testing.T) {
	validPCM := encodePCM16([]int16{0, 0})

	// Non-PCM extensible GUID.
	badGUID := buildWAVBytes(16000, 1, 16, 0xFFFE, nil, validPCM)
	badGUID[len(badGUID)-len(validPCM)-10] ^= 0xFF

	// Truncated JUNK chunk with 0xFFFFFFFF size.
	truncJunk := buildWAVBytes(16000, 1, 16, 1, [][2][]byte{{[]byte("JUNK"), []byte{1, 2}}}, validPCM)
	junkIdx := bytes.Index(truncJunk, []byte("JUNK"))
	binary.LittleEndian.PutUint32(truncJunk[junkIdx+4:junkIdx+8], 0xFFFFFFFF)

	cases := []struct {
		name    string
		raw     []byte
		wantSub string
	}{
		{"too_short", []byte("RIFF"), "too short"},
		{"bad_magic", []byte("NOTARIFFWAVE1234"), "not a RIFF/WAVE"},
		{"missing_fmt", []byte("RIFF\x0c\x00\x00\x00WAVEdata\x00\x00\x00\x00"), "missing fmt"},
		{"missing_data", []byte("RIFF\x1c\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80\x3e\x00\x00\x00\x7d\x00\x00\x02\x00\x10\x00"), "missing data"},
		{"non_pcm_format", buildWAVBytes(16000, 1, 16, 3, nil, validPCM), "audio format 3"},
		{"zero_channels", buildWAVBytes(16000, 0, 16, 1, nil, validPCM), "0 channels"},
		{"wrong_sample_rate", buildWAVBytes(44100, 1, 16, 1, nil, validPCM), "sample rate 44100"},
		{"wrong_bits", buildWAVBytes(16000, 1, 8, 1, nil, validPCM), "bits_per_sample 8"},
		{"bad_extensible_guid", badGUID, "subformat GUID"},
		{"truncated_junk_overflow_guard", truncJunk, "truncated"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseWAV16kMono(tc.raw)
			if err == nil {
				t.Fatalf("expected error for %s, got nil", tc.name)
			}
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("error %q does not contain %q", err.Error(), tc.wantSub)
			}
		})
	}
}

func TestPackFramedAudioSurfaceAndValidEncLen(t *testing.T) {
	// Standard 10s Moonshine geometry: max_samples=160000 -> T1=2499 -> T2=831 -> S_enc=415.
	mFull := &MoonshineManifest{
		MaxSamples:  160000,
		Conv1Kernel: 127,
		Conv1Stride: 64,
		Conv2Kernel: 7,
		Conv2Stride: 3,
		Conv3Kernel: 3,
		Conv3Stride: 2,
		T1Frames:    2499,
		T2Frames:    831,
		SEnc:        415,
	}
	if got := ComputeValidEncLen(0, mFull); got != 1 {
		t.Fatalf("ComputeValidEncLen(0) = %d, want 1", got)
	}
	if got := ComputeValidEncLen(100, mFull); got != 1 {
		t.Fatalf("ComputeValidEncLen(100) = %d, want 1", got)
	}
	if got := ComputeValidEncLen(160000, mFull); got != 415 {
		t.Fatalf("ComputeValidEncLen(160000) = %d, want 415", got)
	}
	if got := ComputeValidEncLen(320000, mFull); got != 415 {
		t.Fatalf("ComputeValidEncLen(320000) = %d, want clamped 415", got)
	}
	// 3s clip = 48000 samples: t1=(48000-127)/64+1=749, t2=(749-7)/3+1=248, s=(248-3)/2+1=123.
	if got := ComputeValidEncLen(48000, mFull); got != 123 {
		t.Fatalf("ComputeValidEncLen(48000) = %d, want 123", got)
	}

	// Small deterministic geometry for exact element-by-element framing & -0.0 canonicalization check.
	mSmall := &MoonshineManifest{
		MaxSamples:  31, // t1=(31-7)/4+1=7, t2=(7-3)/2+1=3, s=(3-1)/1+1=3
		Conv1Kernel: 7,
		Conv1Stride: 4,
		Conv2Kernel: 3,
		Conv2Stride: 2,
		Conv3Kernel: 1,
		Conv3Stride: 1,
		T1Frames:    7,
		T2Frames:    3,
		SEnc:        3,
	}
	negZero := float32(math.Copysign(0, -1))
	audio := make([]float32, 20)
	for i := range audio {
		audio[i] = float32(i) * 0.0625
	}
	audio[0] = negZero
	audio[5] = negZero

	dst := make([]byte, SurfSpan(mSmall.Conv1Kernel, 1, mSmall.T1Frames))
	validLen, err := PackFramedAudioSurface(dst, audio, mSmall)
	if err != nil {
		t.Fatalf("PackFramedAudioSurface: %v", err)
	}
	// n=20 -> t1=(20-7)/4+1=4 -> t2=(4-3)/2+1=1 -> s=1
	if validLen != 1 {
		t.Fatalf("validLen = %d, want 1", validLen)
	}

	rowStride := SurfRow(mSmall.T1Frames)
	for k := 0; k < mSmall.Conv1Kernel; k++ {
		for frame := 0; frame < mSmall.T1Frames; frame++ {
			gotU := binary.LittleEndian.Uint16(dst[k*rowStride+2*frame:])
			if gotU == fp16.NegZero {
				t.Fatalf("frame[%d, %d] contains uncanonicalized -0.0 (0x8000)", k, frame)
			}
			idx := mSmall.Conv1Stride*frame + k
			var wantU uint16
			if idx < len(audio) {
				wantU = canonicalizeFP16(fp16.FromFloat32(audio[idx]))
			}
			if gotU != wantU {
				t.Fatalf("frame[%d, %d] (audio[%d]) = 0x%04x, want 0x%04x", k, frame, idx, gotU, wantU)
			}
		}
	}

	// Wrong surface size must fail closed.
	if _, err := PackFramedAudioSurface(make([]byte, 8), audio, mSmall); err == nil {
		t.Fatalf("expected error on undersized dst buffer")
	}
}
