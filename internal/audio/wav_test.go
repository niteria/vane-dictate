package audio

import (
	"bytes"
	"encoding/binary"
	"math"
	"testing"
)

func buildPCM16WAV(rate, channels int, samples []int16) []byte {
	var b bytes.Buffer
	dataSize := uint32(len(samples) * 2)
	b.WriteString("RIFF")
	_ = binary.Write(&b, binary.LittleEndian, uint32(36+dataSize))
	b.WriteString("WAVE")
	b.WriteString("fmt ")
	_ = binary.Write(&b, binary.LittleEndian, uint32(16))
	_ = binary.Write(&b, binary.LittleEndian, uint16(1))
	_ = binary.Write(&b, binary.LittleEndian, uint16(channels))
	_ = binary.Write(&b, binary.LittleEndian, uint32(rate))
	_ = binary.Write(&b, binary.LittleEndian, uint32(rate*channels*2))
	_ = binary.Write(&b, binary.LittleEndian, uint16(channels*2))
	_ = binary.Write(&b, binary.LittleEndian, uint16(16))
	b.WriteString("data")
	_ = binary.Write(&b, binary.LittleEndian, dataSize)
	for _, s := range samples {
		_ = binary.Write(&b, binary.LittleEndian, s)
	}
	return b.Bytes()
}

func TestDecodeWAV16kMonoAndResample(t *testing.T) {
	// Stereo 16 kHz -> averaged mono.
	raw := buildPCM16WAV(16000, 2, []int16{16384, -16384, 16384, 16384})
	got, err := DecodeWAV16kMono(raw, 16000)
	if err != nil {
		t.Fatalf("DecodeWAV16kMono stereo: %v", err)
	}
	if len(got) != 2 || math.Abs(float64(got[0])) > 1e-4 || math.Abs(float64(got[1]-0.5)) > 1e-4 {
		t.Fatalf("unexpected stereo average: %v", got)
	}

	// 48 kHz -> 16 kHz (3:1 downsampling).
	pcm48 := make([]int16, 480)
	for i := range pcm48 {
		pcm48[i] = 8192
	}
	got48, err := DecodeWAV16kMono(buildPCM16WAV(48000, 1, pcm48), 16000)
	if err != nil {
		t.Fatalf("DecodeWAV16kMono 48k: %v", err)
	}
	if len(got48) != 160 || math.Abs(float64(got48[80]-0.25)) > 1e-3 {
		t.Fatalf("unexpected resampled len=%d val=%v", len(got48), got48[80])
	}
}
