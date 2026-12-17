package audio

import (
	"encoding/binary"
	"fmt"
	"math"
)

// DecodeWAV16kMono decodes a 16-bit PCM or 32-bit IEEE float RIFF/WAVE payload
// into normalized mono float32 samples at targetRate (default 16000 Hz),
// averaging multi-channel audio and linearly resampling when sample rates differ.
func DecodeWAV16kMono(raw []byte, targetRate int) ([]float32, error) {
	if targetRate <= 0 {
		targetRate = 16000
	}
	if len(raw) < 12 || string(raw[0:4]) != "RIFF" || string(raw[8:12]) != "WAVE" {
		return nil, fmt.Errorf("not a RIFF/WAVE file")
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
	total := uint64(len(raw))
	for off+8 <= total {
		id := string(raw[off : off+4])
		size := uint64(binary.LittleEndian.Uint32(raw[off+4 : off+8]))
		off += 8
		avail := total - off
		payloadLen := size
		if payloadLen > avail {
			if id == "data" {
				payloadLen = avail
			} else {
				return nil, fmt.Errorf("wav chunk %q truncated (%d > %d)", id, size, avail)
			}
		}
		payload := raw[off : off+payloadLen]
		switch id {
		case "fmt ":
			if len(payload) < 16 {
				return nil, fmt.Errorf("wav fmt chunk too short (%d)", len(payload))
			}
			audioFormat = binary.LittleEndian.Uint16(payload[0:2])
			numChannels = binary.LittleEndian.Uint16(payload[2:4])
			sampleRate = binary.LittleEndian.Uint32(payload[4:8])
			bitsPerSample = binary.LittleEndian.Uint16(payload[14:16])
			if audioFormat == 0xFFFE && len(payload) >= 40 {
				// WAVE_FORMAT_EXTENSIBLE: subformat first two bytes hold format tag.
				audioFormat = binary.LittleEndian.Uint16(payload[24:26])
			}
			hasFmt = true
		case "data":
			pcmData = payload
			hasData = true
		}
		advance := size
		if advance%2 == 1 {
			advance++
		}
		if advance > avail {
			break
		}
		off += advance
	}

	if !hasFmt || !hasData {
		return nil, fmt.Errorf("wav missing fmt or data chunk")
	}
	if numChannels == 0 || sampleRate == 0 {
		return nil, fmt.Errorf("invalid wav geometry: channels=%d rate=%d", numChannels, sampleRate)
	}

	var mono []float32
	ch := int(numChannels)
	switch {
	case audioFormat == 1 && bitsPerSample == 16:
		frameBytes := ch * 2
		nFrames := len(pcmData) / frameBytes
		mono = make([]float32, nFrames)
		for f := 0; f < nFrames; f++ {
			var acc float32
			base := f * frameBytes
			for c := 0; c < ch; c++ {
				v := int16(binary.LittleEndian.Uint16(pcmData[base+2*c:]))
				acc += float32(v) / 32768.0
			}
			mono[f] = acc / float32(ch)
		}
	case audioFormat == 3 && bitsPerSample == 32:
		frameBytes := ch * 4
		nFrames := len(pcmData) / frameBytes
		mono = make([]float32, nFrames)
		for f := 0; f < nFrames; f++ {
			var acc float32
			base := f * frameBytes
			for c := 0; c < ch; c++ {
				v := math.Float32frombits(binary.LittleEndian.Uint32(pcmData[base+4*c:]))
				acc += v
			}
			mono[f] = acc / float32(ch)
		}
	default:
		return nil, fmt.Errorf("unsupported wav format=%d bits=%d (need 16-bit PCM or 32-bit float)", audioFormat, bitsPerSample)
	}

	if int(sampleRate) == targetRate || len(mono) == 0 {
		return mono, nil
	}
	return resampleLinear(mono, int(sampleRate), targetRate), nil
}

func resampleLinear(in []float32, srcRate, dstRate int) []float32 {
	if len(in) == 0 || srcRate <= 0 || dstRate <= 0 {
		return nil
	}
	ratio := float64(srcRate) / float64(dstRate)
	outLen := int(math.Round(float64(len(in)) / ratio))
	if outLen < 1 {
		outLen = 1
	}
	out := make([]float32, outLen)
	for i := range out {
		srcPos := float64(i) * ratio
		lo := int(math.Floor(srcPos))
		hi := lo + 1
		frac := float32(srcPos - float64(lo))
		if lo >= len(in) {
			lo = len(in) - 1
		}
		if hi >= len(in) {
			hi = len(in) - 1
		}
		out[i] = in[lo]*(1-frac) + in[hi]*frac
	}
	return out
}
