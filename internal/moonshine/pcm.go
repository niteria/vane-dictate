package moonshine

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"os"

	"github.com/aurora-silicon/vane/pkg/fp16"
)

const MoonshineSampleRate = 16000

// KSDATAFORMAT_SUBTYPE_PCM GUID ({00000001-0000-0010-8000-00aa00389b71}).
var ksDataFormatSubtypePCM = [16]byte{
	0x01, 0x00, 0x00, 0x00,
	0x00, 0x00, 0x10, 0x00,
	0x80, 0x00, 0x00, 0xaa,
	0x00, 0x38, 0x9b, 0x71,
}

// ReadWAV16kMono reads and parses a 16 kHz 16-bit PCM (or WAVE_FORMAT_EXTENSIBLE PCM)
// RIFF/WAVE file, averaging multi-channel audio to mono and normalizing to [-1.0, 1.0).
func ReadWAV16kMono(path string) ([]float32, error) {
	return ReadWAVMono(path, MoonshineSampleRate)
}

// ReadWAVMono reads and parses a 16-bit PCM RIFF/WAVE file at expectedSampleRate Hz.
func ReadWAVMono(path string, expectedSampleRate int) ([]float32, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read wav %q: %w", path, err)
	}
	samples, err := ParseWAVMono(raw, expectedSampleRate)
	if err != nil {
		return nil, fmt.Errorf("parse wav %q: %w", path, err)
	}
	return samples, nil
}

// ParseWAV16kMono parses raw 16 kHz RIFF/WAVE bytes into normalized mono float32 samples.
func ParseWAV16kMono(raw []byte) ([]float32, error) {
	return ParseWAVMono(raw, MoonshineSampleRate)
}

// ParseWAVMono parses raw RIFF/WAVE bytes into normalized mono float32 samples at
// expectedSampleRate Hz, handling arbitrary auxiliary chunks (LIST, JUNK, fact, INFO)
// with 32-bit-safe uint64 chunk-size arithmetic.
func ParseWAVMono(raw []byte, expectedSampleRate int) ([]float32, error) {
	if expectedSampleRate <= 0 {
		return nil, fmt.Errorf("expected sample rate %d must be positive", expectedSampleRate)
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

		// RIFF chunks are word-aligned (padded to even size); uint64 avoids uint32 wrap at 0xFFFFFFFF.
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
	if int(sampleRate) != expectedSampleRate {
		return nil, fmt.Errorf("unsupported wav sample rate %d Hz (expected %d Hz)", sampleRate, expectedSampleRate)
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

// ComputeValidEncLen maps the actual input audio sample count (clamped to max_samples)
// through the 3-stage Moonshine conv stem geometry to the number of valid encoder frames
// in [1, s_enc].
func ComputeValidEncLen(sampleCount int, m *MoonshineManifest) int {
	if m == nil || m.SEnc <= 0 {
		return 1
	}
	n := sampleCount
	if n > m.MaxSamples {
		n = m.MaxSamples
	}
	if n < m.Conv1Kernel {
		return 1
	}
	t1 := (n-m.Conv1Kernel)/m.Conv1Stride + 1
	if t1 < m.Conv2Kernel {
		return 1
	}
	t2 := (t1-m.Conv2Kernel)/m.Conv2Stride + 1
	if t2 < m.Conv3Kernel {
		return 1
	}
	s := (t2-m.Conv3Kernel)/m.Conv3Stride + 1
	if s < 1 {
		return 1
	}
	if s > m.SEnc {
		return m.SEnc
	}
	return s
}

// PackFramedAudioSurface performs zero-arithmetic overlapping conv1 framing:
//
//	frame[k, t] = audio[conv1_stride * t + k]  (for k in [0..conv1_kernel-1], t in [0..t1_frames-1])
//
// packing into the [1, conv1_kernel, 1, t1_frames] FP16 ANE surface with 64-byte row alignment
// and FP16 -0.0 -> +0.0 canonicalization. Audio shorter than max_samples is zero-padded;
// audio longer than max_samples is truncated. Returns validEncLen in [1, s_enc].
func PackFramedAudioSurface(dst []byte, samples []float32, m *MoonshineManifest) (int, error) {
	if m == nil {
		return 0, errors.New("nil MoonshineManifest")
	}
	wantDst := SurfSpan(m.Conv1Kernel, 1, m.T1Frames)
	if len(dst) != wantDst {
		return 0, fmt.Errorf("audio_frames surface size %d != expected %d", len(dst), wantDst)
	}
	clear(dst)

	n := len(samples)
	if n > m.MaxSamples {
		n = m.MaxSamples
	}
	rowStride := SurfRow(m.T1Frames)
	stride := m.Conv1Stride
	kernel := m.Conv1Kernel
	t1Frames := m.T1Frames

	for k := 0; k < kernel; k++ {
		rowOff := k * rowStride
		for t := 0; t < t1Frames; t++ {
			idx := stride*t + k
			if idx >= n {
				break
			}
			u := canonicalizeFP16(fp16.FromFloat32(samples[idx]))
			binary.LittleEndian.PutUint16(dst[rowOff+2*t:], u)
		}
	}

	return ComputeValidEncLen(n, m), nil
}
