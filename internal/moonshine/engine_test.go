package moonshine

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"syscall"
	"testing"
	"unsafe"

	"github.com/aurora-silicon/vane/pkg/ane"
	"github.com/aurora-silicon/vane/pkg/fp16"
)

type syntheticSurface struct {
	dir  uint32 // 1 = input, 2 = output
	size uint64
}

func buildSyntheticHWX(chip uint32, surfaces []syntheticSurface, tag string) []byte {
	var subtype uint32
	switch chip {
	case ane.ChipH16:
		subtype = 7
	case ane.ChipH17:
		subtype = 9
	default:
		panic(fmt.Sprintf("unsupported chip %d", chip))
	}

	taskWords := 9 + 2*len(surfaces)
	textBytes := make([]byte, ane.PrologueFrameBytes+4*taskWords)
	binary.LittleEndian.PutUint32(textBytes[ane.PrologueFrameBytes:], uint32(taskWords)<<16)
	recOff := ane.PrologueFrameBytes + 4*9
	for k := range surfaces {
		hdr := (uint32(1) << 29) | (uint32(k) << 23)
		binary.LittleEndian.PutUint32(textBytes[recOff:], hdr)
		binary.LittleEndian.PutUint32(textBytes[recOff+4:], 0)
		recOff += 8
	}

	var cmds bytes.Buffer
	ncmds := uint32(0)

	const textSegSize = 72 + 80
	const fvmlibSegSize = 72 + 80
	const bufRefSize = 32
	const tensorDescSize = 0x90
	progDescSize := 0x10 * (len(surfaces) + 2)
	sizeofcmds := textSegSize + len(surfaces)*(fvmlibSegSize+bufRefSize+tensorDescSize) + progDescSize
	textFileOff := uint32(32 + sizeofcmds)

	{
		seg := make([]byte, textSegSize)
		binary.LittleEndian.PutUint32(seg[0:], 0x19)
		binary.LittleEndian.PutUint32(seg[4:], textSegSize)
		copy(seg[8:24], "__TEXT")
		binary.LittleEndian.PutUint32(seg[0x40:], 1)
		sec := seg[72:]
		copy(sec[0:16], "__text")
		binary.LittleEndian.PutUint64(sec[0x20:], 0x10000)
		binary.LittleEndian.PutUint64(sec[0x28:], uint64(len(textBytes)))
		binary.LittleEndian.PutUint32(sec[0x30:], textFileOff)
		cmds.Write(seg)
		ncmds++
	}

	for k, sf := range surfaces {
		vmBase := uint64(0x200000) + uint64(k)*0x100000
		shortName := fmt.Sprintf("%s_%d", tag, k)
		if len(shortName) > 7 {
			shortName = fmt.Sprintf("b%d", k)
		}

		seg := make([]byte, fvmlibSegSize)
		binary.LittleEndian.PutUint32(seg[0:], 0x19)
		binary.LittleEndian.PutUint32(seg[4:], fvmlibSegSize)
		copy(seg[8:24], "__FVMLIB")
		binary.LittleEndian.PutUint64(seg[0x20:], sf.size)
		binary.LittleEndian.PutUint32(seg[0x3c:], sf.dir)
		binary.LittleEndian.PutUint32(seg[0x40:], 1)
		sec := seg[72:]
		copy(sec[0:16], shortName)
		binary.LittleEndian.PutUint64(sec[0x20:], vmBase)
		binary.LittleEndian.PutUint64(sec[0x28:], sf.size)
		cmds.Write(seg)
		ncmds++

		refCmd := make([]byte, bufRefSize)
		binary.LittleEndian.PutUint32(refCmd[0:], 0x40)
		binary.LittleEndian.PutUint32(refCmd[4:], bufRefSize)
		copy(refCmd[24:32], shortName)
		cmds.Write(refCmd)
		ncmds++

		td := make([]byte, tensorDescSize)
		binary.LittleEndian.PutUint32(td[0:], 4)
		binary.LittleEndian.PutUint32(td[4:], tensorDescSize)
		binary.LittleEndian.PutUint32(td[8:], 3)
		binary.LittleEndian.PutUint32(td[0x14:], sf.dir)
		binary.LittleEndian.PutUint32(td[0x28:], 1)
		binary.LittleEndian.PutUint64(td[0x50:], sf.size)
		binary.LittleEndian.PutUint32(td[0x7c:], 0x80)
		copy(td[0x80:0x90], shortName)
		cmds.Write(td)
		ncmds++
	}

	{
		pd := make([]byte, progDescSize)
		binary.LittleEndian.PutUint32(pd[0:], 4)
		binary.LittleEndian.PutUint32(pd[4:], uint32(progDescSize))
		binary.LittleEndian.PutUint32(pd[8:], 4)
		for k := range surfaces {
			vmBase := uint64(0x200000) + uint64(k)*0x100000
			binary.LittleEndian.PutUint64(pd[0x10*(k+1):], vmBase)
		}
		cmds.Write(pd)
		ncmds++
	}

	hdr := make([]byte, 32)
	binary.LittleEndian.PutUint32(hdr[0x00:], 0xbeefface)
	binary.LittleEndian.PutUint32(hdr[0x04:], 0x80)
	binary.LittleEndian.PutUint32(hdr[0x08:], subtype)
	binary.LittleEndian.PutUint32(hdr[0x0c:], 2)
	binary.LittleEndian.PutUint32(hdr[0x10:], ncmds)
	binary.LittleEndian.PutUint32(hdr[0x14:], uint32(cmds.Len()))
	binary.LittleEndian.PutUint32(hdr[0x18:], 0x200000)
	binary.LittleEndian.PutUint32(hdr[0x1c:], 0)

	var out bytes.Buffer
	out.Write(hdr)
	out.Write(cmds.Bytes())
	out.Write(textBytes)
	return out.Bytes()
}

type trackingMockTransport struct {
	*ane.MockTransport
	hwxCompute        func(tag string, inputs [][]byte, outSize int) []byte
	fdToTag           map[int]string
	hwxToTag          map[string]string
	openFDs           map[int]bool
	loadedFDs         map[int]bool
	openCount         int
	closeCount        int
	mmapCount         int
	munmapCount       int
	activeMmaps       map[uintptr]int
	closedBeforeUnmap int
	failLoadAt        int
	failLoadErr       error
	maxLoadedPrograms int
	loadCalls         int
}

func newTrackingMockTransport(chip uint32, compute func(tag string, inputs [][]byte, outSize int) []byte) *trackingMockTransport {
	mt := ane.NewMockTransport(map[string]ane.MockDeviceSpec{
		"/dev/accel/accel0": {
			ABIVersion:  ane.ABIV3,
			ChipFamily:  chip,
			SectionSize: 16 << 20,
			BindSize:    64 << 20,
			ExecIOSize:  64 << 20,
		},
	}, nil)
	return &trackingMockTransport{
		MockTransport: mt,
		hwxCompute:    compute,
		fdToTag:       map[int]string{},
		hwxToTag:      map[string]string{},
		openFDs:       map[int]bool{},
		loadedFDs:     map[int]bool{},
		activeMmaps:   map[uintptr]int{},
	}
}

func (t *trackingMockTransport) Open(path string) (int, error) {
	fd, err := t.MockTransport.Open(path)
	if err != nil {
		return fd, err
	}
	t.openCount++
	t.openFDs[fd] = true
	return fd, nil
}

func (t *trackingMockTransport) Close(fd int) error {
	for ptr, owner := range t.activeMmaps {
		if owner == fd {
			t.closedBeforeUnmap++
			delete(t.activeMmaps, ptr)
		}
	}
	delete(t.openFDs, fd)
	delete(t.loadedFDs, fd)
	delete(t.fdToTag, fd)
	t.closeCount++
	return t.MockTransport.Close(fd)
}

func (t *trackingMockTransport) Mmap(fd int, offset int64, length int, prot int, flags int) ([]byte, error) {
	buf, err := t.MockTransport.Mmap(fd, offset, length, prot, flags)
	if err != nil {
		return nil, err
	}
	t.mmapCount++
	if len(buf) > 0 {
		t.activeMmaps[uintptr(unsafe.Pointer(&buf[0]))] = fd
	}
	return buf, nil
}

func (t *trackingMockTransport) Munmap(b []byte) error {
	t.munmapCount++
	if len(b) > 0 {
		delete(t.activeMmaps, uintptr(unsafe.Pointer(&b[0])))
	}
	return t.MockTransport.Munmap(b)
}

func (t *trackingMockTransport) H16Load(fd int, hwx []byte, sections [4]struct {
	Kind uint32
	Data []byte
}) (ane.H16LoadArgs, error) {
	t.loadCalls++
	if t.failLoadAt > 0 && t.loadCalls == t.failLoadAt {
		if t.failLoadErr != nil {
			return ane.H16LoadArgs{}, t.failLoadErr
		}
		return ane.H16LoadArgs{}, syscall.ENOMEM
	}
	if t.maxLoadedPrograms > 0 && len(t.loadedFDs) >= t.maxLoadedPrograms {
		return ane.H16LoadArgs{}, syscall.ENOSPC
	}
	args, err := t.MockTransport.H16Load(fd, hwx, sections)
	if err != nil {
		return ane.H16LoadArgs{}, err
	}
	t.loadedFDs[fd] = true
	tag := t.hwxToTag[string(hwx)]
	t.fdToTag[fd] = tag
	return args, nil
}

func (t *trackingMockTransport) H16Exec(fd int, bufs [][]byte, surfaceCount int, inPlace bool) error {
	tag, ok := t.fdToTag[fd]
	if !ok {
		return syscall.EINVAL
	}
	if t.hwxCompute != nil {
		t.MockTransport.ComputeFn = func(inputs [][]byte, outSize int) []byte {
			return t.hwxCompute(tag, inputs, outSize)
		}
	} else {
		t.MockTransport.ComputeFn = nil
	}
	return t.MockTransport.H16Exec(fd, bufs, surfaceCount, inPlace)
}

func (t *trackingMockTransport) assertZeroLeaks(tb *testing.T) {
	tb.Helper()
	if len(t.openFDs) != 0 {
		tb.Fatalf("leaked open FDs: %v (opened=%d closed=%d)", t.openFDs, t.openCount, t.closeCount)
	}
	if len(t.activeMmaps) != 0 {
		tb.Fatalf("leaked active mmaps: %d (mapped=%d unmapped=%d)", len(t.activeMmaps), t.mmapCount, t.munmapCount)
	}
	if t.closedBeforeUnmap != 0 {
		tb.Fatalf("closed FD before munmap %d times", t.closedBeforeUnmap)
	}
}

type mockMoonshineBundle struct {
	dir        string
	manifest   MoonshineManifest
	hwxToTag   map[string]string
	tagOutSize map[string]int
	decInOffs  []int
	xkvOutOffs []int
	decOutOffs []int
}

func writeSingleStageChain(t *testing.T, dir, rel string, chip uint32, inSizes, outSizes []int, tag string, hwxToTag map[string]string, tagOutSize map[string]int) (string, []int, []int) {
	t.Helper()
	chainDir := filepath.Join(dir, rel)
	if err := os.MkdirAll(chainDir, 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", chainDir, err)
	}
	var surfs []syntheticSurface
	var stageInputs []map[string]any
	inOffsets := make([]int, len(inSizes))

	if len(inSizes) <= 3 {
		for i, sz := range inSizes {
			surfs = append(surfs, syntheticSurface{dir: 1, size: uint64(sz)})
			stageInputs = append(stageInputs, map[string]any{
				"from":  "input",
				"index": i,
			})
		}
	} else {
		slots := make([]map[string]any, len(inSizes))
		packedBytes := 0
		for i, sz := range inSizes {
			inOffsets[i] = packedBytes
			slots[i] = map[string]any{
				"from":       "input",
				"index":      i,
				"dst_offset": packedBytes,
				"bytes":      sz,
			}
			packedBytes = AlignUp(packedBytes+sz, 64)
		}
		surfs = append(surfs, syntheticSurface{dir: 1, size: uint64(packedBytes)})
		stageInputs = []map[string]any{
			{
				"from":  "packed",
				"slots": slots,
			},
		}
	}

	stageOutputs := make([]map[string]any, len(outSizes))
	outOffsets := make([]int, len(outSizes))
	totalOut := 0
	for i, sz := range outSizes {
		outOffsets[i] = totalOut
		stageOutputs[i] = map[string]any{
			"name":   fmt.Sprintf("out_%d", i),
			"offset": totalOut,
			"bytes":  sz,
		}
		totalOut = AlignUp(totalOut+sz, 64)
	}
	surfs = append(surfs, syntheticSurface{dir: 2, size: uint64(totalOut)})
	hwx := buildSyntheticHWX(chip, surfs, tag)
	hwxToTag[string(hwx)] = tag
	tagOutSize[tag] = totalOut

	if err := os.WriteFile(filepath.Join(chainDir, "stage_00.hwx"), hwx, 0o644); err != nil {
		t.Fatalf("write hwx: %v", err)
	}

	stageMan := map[string]any{
		"verification": "semantic",
		"outputs":      stageOutputs,
	}
	stageManRaw, err := json.MarshalIndent(stageMan, "", "  ")
	if err != nil {
		t.Fatalf("marshal stage manifest: %v", err)
	}
	if err := os.WriteFile(filepath.Join(chainDir, "stage_00_manifest.json"), stageManRaw, 0o644); err != nil {
		t.Fatalf("write stage manifest: %v", err)
	}

	inputs := make([]map[string]any, len(inSizes))
	for i, sz := range inSizes {
		inputs[i] = map[string]any{"name": fmt.Sprintf("in_%d", i), "bytes": sz}
	}
	outputs := make([]map[string]any, len(outSizes))
	for i := range outSizes {
		outputs[i] = map[string]any{
			"name":   fmt.Sprintf("out_%d", i),
			"stage":  "stage_00",
			"output": i,
		}
	}

	chainDoc := map[string]any{
		"version":                 2,
		"kind":                    "dag",
		"verification":            "semantic",
		"requires_non_nan_inputs": true,
		"requires_ne_norm_inputs": true,
		"inputs":                  inputs,
		"outputs":                 outputs,
		"stages": []any{
			map[string]any{
				"name":     "stage_00",
				"hwx":      "stage_00.hwx",
				"manifest": "stage_00_manifest.json",
				"inputs":   stageInputs,
			},
		},
	}

	rawChain, err := json.MarshalIndent(chainDoc, "", "  ")
	if err != nil {
		t.Fatalf("marshal chain: %v", err)
	}
	chainPath := filepath.Join(chainDir, "chain.json")
	if err := os.WriteFile(chainPath, rawChain, 0o644); err != nil {
		t.Fatalf("write chain.json: %v", err)
	}
	return filepath.ToSlash(filepath.Join(rel, "chain.json")), inOffsets, outOffsets
}

func createMockMoonshineBundle(t *testing.T) mockMoonshineBundle {
	t.Helper()
	dir := t.TempDir()
	hwxToTag := map[string]string{}
	tagOutSize := map[string]int{}

	// Tiny valid Moonshine geometry:
	// d_model=8, num_heads=2, head_dim=4, rotary_dim=4, raw_rotary_dim=4, enc_layers=2, dec_layers=2, vocab_size=8.
	// max_samples=63, conv1 k=7 s=4 -> T1=15, conv2 k=3 s=2 -> T2=7, conv3 k=3 s=2 -> S_enc=3.
	const (
		dModel     = 8
		numHeads   = 2
		headDim    = 4
		rotaryDim  = 4
		encLayers  = 2
		decLayers  = 2
		vocabSize  = 8
		maxSamples = 63
		conv1K     = 7
		conv1S     = 4
		conv2K     = 3
		conv2S     = 2
		conv3K     = 3
		conv3S     = 2
		t1Frames   = 15
		t2Frames   = 7
		sEnc       = 3
		maxDecLen  = 6
	)

	audioBytes := SurfSpan(conv1K, 1, t1Frames)
	encBytes := SurfSpan(dModel, 1, sEnc)
	encMaskBytes := SurfRow(sEnc)
	xDecBytes := SurfSpan(dModel, 1, 1)
	ropeBytes := SurfSpan(1, rotaryDim/2, 1)
	selfMaskBytes := SurfRow(maxDecLen)
	selfKVBytes := SurfSpan(numHeads, maxDecLen-1, headDim)
	selfKVNewBytes := SurfSpan(numHeads, 1, headDim)
	crossKBytes := SurfSpan(numHeads, headDim, sEnc)
	crossVBytes := SurfSpan(numHeads, sEnc, headDim)

	stemChain, _, _ := writeSingleStageChain(t, dir, "encoder_stem", ane.ChipH17,
		[]int{audioBytes}, []int{encBytes}, "stem", hwxToTag, tagOutSize)
	enc0, _, _ := writeSingleStageChain(t, dir, "encoder/chunk_00", ane.ChipH17,
		[]int{encBytes, encMaskBytes}, []int{encBytes}, "enc0", hwxToTag, tagOutSize)
	enc1, _, _ := writeSingleStageChain(t, dir, "encoder/chunk_01", ane.ChipH17,
		[]int{encBytes, encMaskBytes}, []int{encBytes}, "enc1", hwxToTag, tagOutSize)
	xkvChain, _, xkvOutOffs := writeSingleStageChain(t, dir, "cross_kv", ane.ChipH17,
		[]int{encBytes}, []int{crossKBytes, crossVBytes, crossKBytes, crossVBytes}, "xkv", hwxToTag, tagOutSize)
	dec0, decInOffs, decOutOffs := writeSingleStageChain(t, dir, "decoder/chunk_00", ane.ChipH17,
		[]int{
			xDecBytes, ropeBytes, ropeBytes, selfMaskBytes, encMaskBytes,
			selfKVBytes, selfKVBytes, crossKBytes, crossVBytes,
			selfKVBytes, selfKVBytes, crossKBytes, crossVBytes,
		},
		[]int{xDecBytes, selfKVNewBytes, selfKVNewBytes, selfKVNewBytes, selfKVNewBytes},
		"dec0", hwxToTag, tagOutSize)
	fnChain, _, _ := writeSingleStageChain(t, dir, "final_norm", ane.ChipH17,
		[]int{xDecBytes}, []int{xDecBytes}, "fn", hwxToTag, tagOutSize)
	lm0, _, _ := writeSingleStageChain(t, dir, "lm_head/chunk_00", ane.ChipH17,
		[]int{xDecBytes}, []int{SurfSpan(4, 1, 1)}, "lm0", hwxToTag, tagOutSize)
	lm1, _, _ := writeSingleStageChain(t, dir, "lm_head/chunk_01", ane.ChipH17,
		[]int{xDecBytes}, []int{SurfSpan(4, 1, 1)}, "lm1", hwxToTag, tagOutSize)

	// Embedding table: embed[tok][0] = float16(tok + 1) so mock decoder knows which token was fed.
	embed := make([]byte, vocabSize*dModel*2)
	for tok := 0; tok < vocabSize; tok++ {
		u := fp16.FromFloat32(float32(tok + 1))
		binary.LittleEndian.PutUint16(embed[tok*dModel*2:], u)
	}
	if err := os.WriteFile(filepath.Join(dir, "embed.bin"), embed, 0o644); err != nil {
		t.Fatalf("write embed.bin: %v", err)
	}

	// SentencePiece tokenizer.json: 0=<unk>, 1=<s>, 2=</s>, 3=▁Hi, 4=▁world, 5=!, 6=<0xF0>, 7=▁ok
	tokDoc := map[string]any{
		"version": "1.0",
		"added_tokens": []any{
			map[string]any{"id": 0, "content": "<unk>", "normalized": false, "special": true},
			map[string]any{"id": 1, "content": "<s>", "normalized": false, "special": true},
			map[string]any{"id": 2, "content": "</s>", "normalized": false, "special": true},
		},
		"normalizer": map[string]any{
			"type": "Sequence",
			"normalizers": []any{
				map[string]any{"type": "Prepend", "prepend": "▁"},
				map[string]any{"type": "Replace", "pattern": map[string]any{"String": " "}, "content": "▁"},
			},
		},
		"pre_tokenizer": nil,
		"decoder": map[string]any{
			"type": "Sequence",
			"decoders": []any{
				map[string]any{"type": "Replace", "pattern": map[string]any{"String": "▁"}, "content": " "},
				map[string]any{"type": "ByteFallback"},
				map[string]any{"type": "Fuse"},
				map[string]any{"type": "Strip", "content": " ", "start": 1, "stop": 0},
			},
		},
		"model": map[string]any{
			"type":          "BPE",
			"unk_token":     "<unk>",
			"fuse_unk":      true,
			"byte_fallback": true,
			"vocab": map[string]int32{
				"<unk>":  0,
				"<s>":    1,
				"</s>":   2,
				"▁Hi":    3,
				"▁world": 4,
				"!":      5,
				"▁again": 6,
				"▁ok":    7,
			},
			"merges": []any{},
		},
	}
	tokRaw, err := json.Marshal(tokDoc)
	if err != nil {
		t.Fatalf("marshal tokenizer: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), tokRaw, 0o644); err != nil {
		t.Fatalf("write tokenizer.json: %v", err)
	}

	manifest := MoonshineManifest{
		Version:             1,
		ModelType:           "moonshine",
		ModelName:           "mock-moonshine-tiny",
		Target:              "h17",
		DType:               "fp16",
		DModel:              dModel,
		IntermediateSize:    16,
		NumHeads:            numHeads,
		HeadDim:             headDim,
		RotaryDim:           rotaryDim,
		RawRotaryDim:        rotaryDim,
		PartialRotaryFactor: 1.0,
		RopeTheta:           10000.0,
		RopeLayout:          "half_split_prepermuted",
		EncoderLayers:       encLayers,
		DecoderLayers:       decLayers,
		VocabSize:           vocabSize,
		SampleRate:          16000,
		MaxSecs:             float64(maxSamples) / 16000.0,
		MaxSamples:          maxSamples,
		T1Frames:            t1Frames,
		T2Frames:            t2Frames,
		SEnc:                sEnc,
		MaxDecLen:           maxDecLen,
		BOSID:               1,
		EOSID:               2,
		PadID:               2,
		DecoderStartTokenID: 1,
		Conv1Kernel:         conv1K,
		Conv1Stride:         conv1S,
		Conv2Kernel:         conv2K,
		Conv2Stride:         conv2S,
		Conv3Kernel:         conv3K,
		Conv3Stride:         conv3S,
		LNEps:               1e-5,
		GNEps:               1e-5,
		LNPrescale:          0.03125,
		MaskValue:           -1000.0,
		EmbedPath:           "embed.bin",
		TokenizerPath:       "tokenizer.json",
		EncoderStemChain:    stemChain,
		EncoderChunks: []LayerChunkRef{
			{Chain: enc0, LayerStart: 0, LayerCount: 1},
			{Chain: enc1, LayerStart: 1, LayerCount: 1},
		},
		CrossKVChain: xkvChain,
		DecoderChunks: []LayerChunkRef{
			{Chain: dec0, LayerStart: 0, LayerCount: 2},
		},
		FinalNormChain: fnChain,
		LMHeadChunks: []LmHeadChunkRef{
			{Chain: lm0, VocabStart: 0, VocabCount: 4},
			{Chain: lm1, VocabStart: 4, VocabCount: 4},
		},
	}
	mRaw, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		t.Fatalf("marshal manifest: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "manifest.json"), mRaw, 0o644); err != nil {
		t.Fatalf("write manifest.json: %v", err)
	}
	return mockMoonshineBundle{
		dir:        dir,
		manifest:   manifest,
		hwxToTag:   hwxToTag,
		tagOutSize: tagOutSize,
		decInOffs:  decInOffs,
		xkvOutOffs: xkvOutOffs,
		decOutOffs: decOutOffs,
	}
}

func TestManifestValidation(t *testing.T) {
	b := createMockMoonshineBundle(t)
	m, err := LoadMoonshineManifest(b.dir)
	if err != nil {
		t.Fatalf("LoadMoonshineManifest(dir): %v", err)
	}
	if m.DModel != 8 || m.SEnc != 3 {
		t.Fatalf("unexpected manifest: %+v", m)
	}

	// Unknown JSON field must fail closed.
	badJSON := `{"version":1,"model_type":"moonshine","unknown_extra":42}`
	if _, err := ParseMoonshineManifest([]byte(badJSON), b.dir); err == nil {
		t.Fatalf("expected error on unknown manifest field")
	}

	// Trailing JSON data must fail closed.
	rawValid, _ := os.ReadFile(filepath.Join(b.dir, "manifest.json"))
	if _, err := ParseMoonshineManifest(append(rawValid, []byte("{}")...), b.dir); err == nil {
		t.Fatalf("expected error on trailing JSON data")
	}

	// Mutate key invariants and verify rejection.
	badMutations := []struct {
		name   string
		mutate func(*MoonshineManifest)
	}{
		{"bad_version", func(m *MoonshineManifest) { m.Version = 2 }},
		{"bad_model_type", func(m *MoonshineManifest) { m.ModelType = "whisper" }},
		{"bad_dtype", func(m *MoonshineManifest) { m.DType = "int4" }},
		{"bad_rope_layout", func(m *MoonshineManifest) { m.RopeLayout = "interleaved" }},
		{"bad_head_dim", func(m *MoonshineManifest) { m.HeadDim = 3 }},
		{"odd_rotary_dim", func(m *MoonshineManifest) { m.RotaryDim = 3 }},
		{"bad_s_enc", func(m *MoonshineManifest) { m.SEnc = 99 }},
		{"bad_max_dec_len", func(m *MoonshineManifest) { m.MaxDecLen = 1 }},
		{"positive_mask", func(m *MoonshineManifest) { m.MaskValue = 1.0 }},
		{"eos_oob", func(m *MoonshineManifest) { m.EOSID = 999 }},
		{"enc_chunk_gap", func(m *MoonshineManifest) { m.EncoderChunks[1].LayerStart = 2 }},
		{"lm_chunk_gap", func(m *MoonshineManifest) { m.LMHeadChunks[1].VocabCount = 3 }},
	}
	for _, tc := range badMutations {
		t.Run(tc.name, func(t *testing.T) {
			cp := *m
			cp.EncoderChunks = append([]LayerChunkRef(nil), m.EncoderChunks...)
			cp.DecoderChunks = append([]LayerChunkRef(nil), m.DecoderChunks...)
			cp.LMHeadChunks = append([]LmHeadChunkRef(nil), m.LMHeadChunks...)
			tc.mutate(&cp)
			if err := cp.Validate(); err == nil {
				t.Fatalf("Validate(%s): expected error, got nil", tc.name)
			}
		})
	}
}

func TestRoPETablesMasksAndGreedyArgmax(t *testing.T) {
	cosT, sinT := BuildDecoderRoPETables(5, 32, 32, 10000.0)
	if len(cosT) != 5 || len(sinT) != 5 {
		t.Fatalf("unexpected RoPE table lengths: %d/%d", len(cosT), len(sinT))
	}
	wantBytes := SurfSpan(1, 16, 1)
	if len(cosT[0]) != wantBytes || len(sinT[0]) != wantBytes {
		t.Fatalf("RoPE surface size = %d/%d, want %d", len(cosT[0]), len(sinT[0]), wantBytes)
	}
	// At pos=0, cos=1.0 and sin=0.0 (+0.0, never -0.0) for all 16 frequencies.
	for i := 0; i < 16; i++ {
		cU := binary.LittleEndian.Uint16(cosT[0][i*RowAlignBytes:])
		sU := binary.LittleEndian.Uint16(sinT[0][i*RowAlignBytes:])
		if fp16.ToFloat32(cU) != 1.0 {
			t.Fatalf("pos=0 cos[%d] = %v, want 1.0", i, fp16.ToFloat32(cU))
		}
		if sU != fp16.PosZero {
			t.Fatalf("pos=0 sin[%d] = 0x%04x, want +0.0", i, sU)
		}
	}
	// At pos=3, freq 0 has invFreq=1.0 -> cos(3), sin(3).
	gotC := fp16.ToFloat32(binary.LittleEndian.Uint16(cosT[3][0:]))
	wantC := fp16.ToFloat32(fp16.FromFloat32(float32(math.Cos(3.0))))
	if gotC != wantC {
		t.Fatalf("pos=3 cos[0] = %v, want %v", gotC, wantC)
	}

	// FillEncMask check.
	maskU := fp16.FromFloat32(-1000.0)
	encMask := make([]byte, SurfRow(5))
	FillEncMask(encMask, 3, 5, maskU)
	for col := 0; col < 5; col++ {
		got := binary.LittleEndian.Uint16(encMask[2*col:])
		want := fp16.PosZero
		if col >= 3 {
			want = maskU
		}
		if got != want {
			t.Fatalf("encMask[%d] = 0x%04x, want 0x%04x", col, got, want)
		}
	}

	// FillDecodeMask check.
	decMask := make([]byte, SurfRow(5))
	FillDecodeMask(decMask, 2, 5, maskU)
	// Valid: [0, 1] and [4]; masked: [2, 3].
	for col := 0; col < 5; col++ {
		got := binary.LittleEndian.Uint16(decMask[2*col:])
		want := fp16.PosZero
		if col >= 2 && col < 4 {
			want = maskU
		}
		if got != want {
			t.Fatalf("decMask[%d] = 0x%04x, want 0x%04x", col, got, want)
		}
	}

	// GreedyArgmax edge cases.
	nan := float32(math.NaN())
	negInf := float32(math.Inf(-1))
	if _, err := GreedyArgmax(nil); err == nil {
		t.Fatalf("expected error on empty logits")
	}
	if _, err := GreedyArgmax([]float32{nan, negInf, nan}); err == nil {
		t.Fatalf("expected error when all logits are NaN/-Inf")
	}
	if id, err := GreedyArgmax([]float32{nan, -5.0, -2.5, -2.5, negInf}); err != nil || id != 2 {
		t.Fatalf("GreedyArgmax tie/NaN = (%d, %v), want (2, nil)", id, err)
	}
}

func makeDeterministicMockCompute(t *testing.T, b mockMoonshineBundle, seqByCall [][]int32) func(tag string, inputs [][]byte, outSize int) []byte {
	t.Helper()
	var (
		utteranceIdx = -1
		decStep      = 0
		lastEncMask  []byte
		lastCrossTag uint16
	)
	encMaskBytes := SurfRow(b.manifest.SEnc)
	return func(tag string, inputs [][]byte, _ int) []byte {
		out := make([]byte, b.tagOutSize[tag])
		switch tag {
		case "stem":
			utteranceIdx++
			decStep = 0
			copy(out[:2], inputs[0][:2])
		case "enc0", "enc1":
			lastEncMask = append([]byte(nil), inputs[1]...)
			copy(out, inputs[0])
		case "xkv":
			lastCrossTag = fp16.FromFloat32(float32(utteranceIdx + 10))
			for _, off := range b.xkvOutOffs {
				binary.LittleEndian.PutUint16(out[off:off+2], lastCrossTag)
			}
		case "dec0":
			packed := inputs[0]
			cosOff := b.decInOffs[1]
			crossMaskOff := b.decInOffs[4]
			selfK0Off := b.decInOffs[5]
			crossK0Off := b.decInOffs[7]
			selfK1Off := b.decInOffs[9]

			gotCrossMask := packed[crossMaskOff : crossMaskOff+encMaskBytes]
			if !bytes.Equal(gotCrossMask, lastEncMask) {
				t.Errorf("decoder cross_mask mismatch vs encoder enc_mask")
			}
			gotCross := binary.LittleEndian.Uint16(packed[crossK0Off : crossK0Off+2])
			if gotCross != lastCrossTag {
				t.Errorf("decoder crossK stamp = 0x%04x, want 0x%04x (utterance %d)", gotCross, lastCrossTag, utteranceIdx)
			}
			gotSelfK0 := binary.LittleEndian.Uint16(packed[selfK0Off : selfK0Off+2])
			gotSelfK1 := binary.LittleEndian.Uint16(packed[selfK1Off : selfK1Off+2])
			if decStep == 0 {
				if gotSelfK0 != 0x0000 || gotSelfK1 != 0x0000 {
					t.Errorf("utterance %d decStep 0 self_k_cache slot 0 = (0x%04x, 0x%04x), want (0x0000, 0x0000)", utteranceIdx, gotSelfK0, gotSelfK1)
				}
			} else {
				wantSlot0 := fp16.FromFloat32(1.0)
				if gotSelfK0 != wantSlot0 || gotSelfK1 != wantSlot0 {
					t.Errorf("utterance %d decStep %d self_k_cache slot 0 = (0x%04x, 0x%04x), want (0x%04x, 0x%04x)", utteranceIdx, decStep, gotSelfK0, gotSelfK1, wantSlot0, wantSlot0)
				}
			}
			cos0 := fp16.ToFloat32(binary.LittleEndian.Uint16(packed[cosOff : cosOff+2]))
			if decStep == 0 && cos0 != 1.0 {
				t.Errorf("decoder step 0 cos[0] = %v, want 1.0", cos0)
			}
			if decStep > 0 && cos0 == 1.0 {
				t.Errorf("decoder step %d cos[0] unexpectedly remained 1.0", decStep)
			}
			seq := seqByCall[utteranceIdx%len(seqByCall)]
			targetTok := int32(2) // EOS default
			if decStep < len(seq) {
				targetTok = seq[decStep]
			}
			binary.LittleEndian.PutUint16(out[b.decOutOffs[0]:b.decOutOffs[0]+2], fp16.FromFloat32(float32(targetTok)))
			for k := 1; k < len(b.decOutOffs); k++ {
				off := b.decOutOffs[k]
				binary.LittleEndian.PutUint16(out[off:off+2], fp16.FromFloat32(float32(decStep+1)))
			}
			decStep++
		case "fn":
			copy(out, inputs[0])
		case "lm0", "lm1":
			target := int(fp16.ToFloat32(binary.LittleEndian.Uint16(inputs[0][0:2])))
			base := 0
			if tag == "lm1" {
				base = 4
			}
			for v := 0; v < 4; v++ {
				score := float32(-1.0)
				if base+v == target {
					score = 10.0
				}
				binary.LittleEndian.PutUint16(out[v*RowAlignBytes:], fp16.FromFloat32(score))
			}
		}
		return out
	}
}

func TestEngineResidentPhaseSwapStreamAndMultiUtterance(t *testing.T) {
	b := createMockMoonshineBundle(t)

	// Modes:
	// 0 = unlimited slots -> resident (all 8 chains resident)
	// 5 = fits encode (4 chains) OR decode (4 chains), not both -> phase-swapped
	// 4 = fits decode (4 chains), encode + decode fails, wait: encode has 4 chains too; use max=4 so encode fits (4) and decode hits ENOSPC (5th) -> phase-swapped!
	// 3 = encode alone (4 chains) hits ENOSPC -> stream-encode! Wait: decode has 4 chains (dec0, fn, lm0, lm1), so for stream-encode test make decode fit or test ENOSPC during encode with 4 chains:
	// Let's test max=0 (resident), max=4 (phase-swapped: 4 encode chains fit, 5th chain ENOSPC), and a 2-utterance run in each!
	modes := []struct {
		name     string
		maxProgs int
		wantMode string
	}{
		{"resident", 0, "resident"},
		{"phase_swapped", 4, "phase-swapped"},
	}

	for _, mc := range modes {
		t.Run(mc.name, func(t *testing.T) {
			// Utterance 0 emits [3 ("▁Hi"), 4 ("▁world"), 5 ("!"), 2 ("</s>")] -> "Hi world!"
			// Utterance 1 emits [3 ("▁Hi"), 6 ("▁again"), 2 ("</s>")] -> "Hi again"
			seqs := [][]int32{
				{3, 4, 5, 2},
				{3, 6, 2},
			}
			tr := newTrackingMockTransport(ane.ChipH17, makeDeterministicMockCompute(t, b, seqs))
			tr.hwxToTag = b.hwxToTag
			tr.maxLoadedPrograms = mc.maxProgs

			eng, err := OpenMoonshineEngine(tr, b.dir, EngineOptions{InPlace: true})
			if err != nil {
				t.Fatalf("OpenMoonshineEngine: %v", err)
			}
			if eng.ResidencyMode() != mc.wantMode {
				t.Fatalf("ResidencyMode = %q, want %q", eng.ResidencyMode(), mc.wantMode)
			}

			// Utterance 1: full 63-sample audio -> validEncLen=3.
			var streamed1 strings.Builder
			res1, err := eng.TranscribePCM(make([]float32, 63), TranscribeConfig{}, func(_ int32, chunk string) {
				streamed1.WriteString(chunk)
			})
			if err != nil {
				t.Fatalf("TranscribePCM #1: %v", err)
			}
			if res1.Text != "Hi world!" || streamed1.String() != "Hi world!" {
				t.Fatalf("utterance #1 text=%q streamed=%q, want \"Hi world!\"", res1.Text, streamed1.String())
			}
			if res1.StopReason != "eos" || res1.ValidEncLen != 3 || !reflect.DeepEqual(res1.GeneratedTokens, []int32{3, 4, 5}) {
				t.Fatalf("utterance #1 unexpected result: %+v", res1)
			}

			// Utterance 2 (reuse engine): shorter 30-sample audio -> validEncLen=1.
			res2, err := eng.TranscribePCM(make([]float32, 30), TranscribeConfig{}, nil)
			if err != nil {
				t.Fatalf("TranscribePCM #2: %v", err)
			}
			if res2.Text != "Hi again" || res2.StopReason != "eos" || res2.ValidEncLen != 1 {
				t.Fatalf("utterance #2 unexpected result: %+v", res2)
			}

			// MaxTokens cap test (maxTokens=2 -> stops at "max_tokens" before EOS).
			res3, err := eng.TranscribePCM(make([]float32, 63), TranscribeConfig{MaxTokens: 2}, nil)
			if err != nil {
				t.Fatalf("TranscribePCM #3: %v", err)
			}
			if res3.StopReason != "max_tokens" || res3.GeneratedCount != 2 {
				t.Fatalf("max_tokens stop = %q count=%d, want max_tokens/2", res3.StopReason, res3.GeneratedCount)
			}

			if err := eng.Close(); err != nil {
				t.Fatalf("Close: %v", err)
			}
			// Idempotent Close.
			if err := eng.Close(); err != nil {
				t.Fatalf("second Close: %v", err)
			}
			tr.assertZeroLeaks(t)
		})
	}
}

func TestEngineStreamEncodeAndCtxLimitAndAtomicRollback(t *testing.T) {
	b := createMockMoonshineBundle(t)

	// 1. Stream-encode mode: inject ENOSPC on the 4th load during OpenMoonshineEngine (encode phase has 4 chains)
	// so engine switches to streamEncode=true, while subsequent decode loads (4 chains) succeed.
	t.Run("stream_encode_and_ctx_limit", func(t *testing.T) {
		// Emit non-EOS tokens continuously to hit ctx_limit (max_dec_len=6 -> 1 BOS + 5 generated).
		seqs := [][]int32{{3, 4, 5, 6, 7, 3}}
		tr := newTrackingMockTransport(ane.ChipH17, makeDeterministicMockCompute(t, b, seqs))
		tr.hwxToTag = b.hwxToTag
		tr.failLoadAt = 4
		tr.failLoadErr = syscall.ENOSPC

		eng, err := OpenMoonshineEngine(tr, b.dir, EngineOptions{InPlace: true})
		if err != nil {
			t.Fatalf("OpenMoonshineEngine(stream_encode): %v", err)
		}
		if eng.ResidencyMode() != "stream-encode" {
			t.Fatalf("ResidencyMode = %q, want stream-encode", eng.ResidencyMode())
		}
		res, err := eng.TranscribePCM(make([]float32, 63), TranscribeConfig{}, nil)
		if err != nil {
			t.Fatalf("TranscribePCM(stream_encode): %v", err)
		}
		if res.StopReason != "ctx_limit" || res.GeneratedCount != 5 {
			t.Fatalf("expected ctx_limit with 5 tokens, got stop=%q count=%d", res.StopReason, res.GeneratedCount)
		}
		if err := eng.Close(); err != nil {
			t.Fatalf("Close: %v", err)
		}
		tr.assertZeroLeaks(t)
	})

	// 2. Atomic rollback on fatal ENOMEM mid-load (both during encode and during decode).
	for _, failAt := range []int{2, 6} {
		t.Run(fmt.Sprintf("rollback_fail_at_%d", failAt), func(t *testing.T) {
			tr := newTrackingMockTransport(ane.ChipH17, nil)
			tr.hwxToTag = b.hwxToTag
			tr.failLoadAt = failAt
			tr.failLoadErr = syscall.ENOMEM

			_, err := OpenMoonshineEngine(tr, b.dir, EngineOptions{InPlace: true})
			if !errors.Is(err, syscall.ENOMEM) {
				t.Fatalf("expected ENOMEM, got %v", err)
			}
			tr.assertZeroLeaks(t)
		})
	}
}
