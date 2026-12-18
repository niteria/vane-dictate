package whisper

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
	"github.com/niteria/vane-dictate/internal/tokenizer"
)

type syntheticSurface struct {
	dir  uint32 // 1 = input, 2 = output
	size uint64
}

// buildSyntheticHWX constructs a minimal valid ABI v3 HWX binary accepted by
// ane.PrepareChain and ane.MockTransport.
func buildSyntheticHWX(chip uint32, surfaces []syntheticSurface) []byte {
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
		shortName := fmt.Sprintf("b%d", k)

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
	stageCompute      func(stageIdx int, inputs [][]byte, stageCall int) []byte
	hwxCompute        func(hwx []byte, inputs [][]byte) []byte
	fdToStage         map[int]int
	fdToHWX           map[int][]byte
	stageCalls        map[int]int
	nextStageIdx      int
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

func newTrackingMockTransport(chip uint32, compute func(stageIdx int, inputs [][]byte, stageCall int) []byte) *trackingMockTransport {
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
		stageCompute:  compute,
		fdToStage:     map[int]int{},
		fdToHWX:       map[int][]byte{},
		stageCalls:    map[int]int{},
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
	delete(t.fdToHWX, fd)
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
	t.fdToStage[fd] = t.nextStageIdx
	t.nextStageIdx++
	t.loadedFDs[fd] = true
	t.fdToHWX[fd] = append([]byte(nil), hwx...)
	return args, nil
}

func (t *trackingMockTransport) H16Exec(fd int, bufs [][]byte, surfaceCount int, inPlace bool) error {
	stageIdx, ok := t.fdToStage[fd]
	if !ok {
		return syscall.EINVAL
	}
	call := t.stageCalls[stageIdx]
	t.stageCalls[stageIdx] = call + 1
	hwx := t.fdToHWX[fd]
	if t.hwxCompute != nil {
		t.MockTransport.ComputeFn = func(inputs [][]byte, _ int) []byte {
			return t.hwxCompute(hwx, inputs)
		}
	} else if t.stageCompute != nil {
		t.MockTransport.ComputeFn = func(inputs [][]byte, _ int) []byte {
			return t.stageCompute(stageIdx, inputs, call)
		}
	} else {
		t.MockTransport.ComputeFn = nil
	}
	return t.MockTransport.H16Exec(fd, bufs, surfaceCount, inPlace)
}

// writeSyntheticChain writes a single-stage chain.json + stage_00_manifest.json + stage_00.hwx into dir.
// When len(inSizes) > 3, inputs are packed into one ABI v3 packed input surface at 64B-aligned offsets,
// and the input offsets are returned so test compute callbacks can unpack them cleanly.
func writeSyntheticChain(t *testing.T, dir string, chip uint32, inSizes, outSizes []int, reqNeNorm bool) []int {
	t.Helper()
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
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
	totalOut := 0
	for i, sz := range outSizes {
		stageOutputs[i] = map[string]any{
			"name":   fmt.Sprintf("out_%d", i),
			"offset": totalOut,
			"bytes":  sz,
		}
		totalOut = AlignUp(totalOut+sz, 64)
	}
	surfs = append(surfs, syntheticSurface{dir: 2, size: uint64(totalOut)})
	hwx := buildSyntheticHWX(chip, surfs)
	if err := os.WriteFile(filepath.Join(dir, "stage_00.hwx"), hwx, 0o644); err != nil {
		t.Fatal(err)
	}

	stageMan := map[string]any{
		"verification": "semantic",
		"outputs":      stageOutputs,
	}
	stageManRaw, err := json.MarshalIndent(stageMan, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "stage_00_manifest.json"), stageManRaw, 0o644); err != nil {
		t.Fatal(err)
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
		"requires_ne_norm_inputs": reqNeNorm,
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
	raw, err := json.MarshalIndent(chainDoc, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "chain.json"), raw, 0o644); err != nil {
		t.Fatal(err)
	}
	return inOffsets
}

type tinyWhisperFixture struct {
	dir          string
	dModel       int
	nMels        int
	sLen         int
	ctxLen       int
	encLayers    int
	decLayers    int
	nHeads       int
	headDim      int
	vocabSize    int
	sotID        int32
	enID         int32
	transcID     int32
	noTsID       int32
	eosID        int32
	helloID      int32
	worldID      int32
	suppressID   int32
	beginSupID   int32
	decInOffsets []int
}

func createTinyWhisperFixture(t *testing.T, chip uint32, reqNeNorm bool, includeNegZero bool) tinyWhisperFixture {
	t.Helper()
	return createWhisperFixture(t, chip, 2, reqNeNorm, includeNegZero)
}

func createWhisperFixture(t *testing.T, chip uint32, encChunks int, reqNeNorm bool, includeNegZero bool) tinyWhisperFixture {
	t.Helper()
	dir := t.TempDir()
	f := tinyWhisperFixture{
		dir:        dir,
		dModel:     8,
		nMels:      4,
		sLen:       6,
		ctxLen:     8,
		encLayers:  encChunks,
		decLayers:  2,
		nHeads:     2,
		headDim:    4,
		vocabSize:  12,
		helloID:    0,
		worldID:    1,
		suppressID: 2,
		beginSupID: 3,
		eosID:      7,
		sotID:      8,
		enID:       9,
		transcID:   10,
		noTsID:     11,
	}

	// Minimal ByteLevel BPE tokenizer matching Whisper special token conventions.
	tokDoc := map[string]any{
		"version": "1.0",
		"added_tokens": []any{
			map[string]any{"id": f.eosID, "content": "<|endoftext|>", "special": true},
			map[string]any{"id": f.sotID, "content": "<|startoftranscript|>", "special": true},
			map[string]any{"id": f.enID, "content": "<|en|>", "special": true},
			map[string]any{"id": f.transcID, "content": "<|transcribe|>", "special": true},
			map[string]any{"id": f.noTsID, "content": "<|notimestamps|>", "special": true},
		},
		"pre_tokenizer": map[string]any{
			"type":             "ByteLevel",
			"add_prefix_space": false,
			"trim_offsets":     true,
			"use_regex":        true,
		},
		"model": map[string]any{
			"type": "BPE",
			"vocab": map[string]int32{
				"Hello":     f.helloID,
				"Ġworld":    f.worldID,
				"BAD":       f.suppressID,
				"Ġ":         f.beginSupID,
				"!":         4,
				"a":         5,
				"b":         6,
				"<|extra|>": 7,
			},
			"merges": []string{},
		},
	}
	tokRaw, _ := json.Marshal(tokDoc)
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), tokRaw, 0o644); err != nil {
		t.Fatal(err)
	}

	isMulti := true
	genDoc := GenerationConfig{
		IsMultilingual: &isMulti,
		LangToID: map[string]int32{
			"<|en|>": f.enID,
		},
		TaskToID: map[string]int32{
			"transcribe": f.transcID,
		},
		NoTimestampsTokenID: &f.noTsID,
		SuppressTokens:      []int32{f.suppressID},
		BeginSuppressTokens: []int32{f.beginSupID, f.eosID},
	}
	genRaw, _ := json.Marshal(genDoc)
	if err := os.WriteFile(filepath.Join(dir, "generation_config.json"), genRaw, 0o644); err != nil {
		t.Fatal(err)
	}

	// Embeddings: embed[tok, 0] = float(tok + 1), dec_pos[pos, 0] = float(pos) * 0.25
	embed := make([]byte, f.vocabSize*f.dModel*2)
	for tok := 0; tok < f.vocabSize; tok++ {
		u := fp16.FromFloat32(float32(tok + 1))
		binary.LittleEndian.PutUint16(embed[(tok*f.dModel)*2:], u)
		if includeNegZero {
			binary.LittleEndian.PutUint16(embed[(tok*f.dModel+1)*2:], fp16.NegZero)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "embed.bin"), embed, 0o644); err != nil {
		t.Fatal(err)
	}

	decPos := make([]byte, f.ctxLen*f.dModel*2)
	for pos := 0; pos < f.ctxLen; pos++ {
		u := fp16.FromFloat32(float32(pos) * 0.25)
		binary.LittleEndian.PutUint16(decPos[(pos*f.dModel)*2:], u)
		if includeNegZero {
			binary.LittleEndian.PutUint16(decPos[(pos*f.dModel+1)*2:], fp16.NegZero)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "dec_pos_embed.bin"), decPos, 0o644); err != nil {
		t.Fatal(err)
	}

	encPos := make([]byte, f.dModel*f.sLen*2)
	for d := 0; d < f.dModel; d++ {
		for s := 0; s < f.sLen; s++ {
			u := fp16.FromFloat32(0.5)
			if includeNegZero && d == 1 && s == 0 {
				u = fp16.NegZero
			}
			binary.LittleEndian.PutUint16(encPos[(d*f.sLen+s)*2:], u)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "enc_pos_embed.bin"), encPos, 0o644); err != nil {
		t.Fatal(err)
	}

	melBytes := SurfSpan(f.nMels, 1, 2*f.sLen)
	encBytes := SurfSpan(f.dModel, 1, f.sLen)
	xDecBytes := SurfSpan(f.dModel, 1, 1)
	maskBytes := SurfRow(f.ctxLen)
	selfKVBytes := SurfSpan(f.nHeads, f.ctxLen-1, f.headDim)
	selfKVNewBytes := SurfSpan(f.nHeads, 1, f.headDim)
	crossKBytes := SurfSpan(f.nHeads, f.headDim, f.sLen)
	crossVBytes := SurfSpan(f.nHeads, f.sLen, f.headDim)

	// Stage 0: encoder_stem
	writeSyntheticChain(t, filepath.Join(dir, "encoder_stem"), chip,
		[]int{melBytes, encBytes}, []int{encBytes}, reqNeNorm)
	// Encoder chunks (1 layer each)
	encChunkRefs := make([]LayerChunkRef, encChunks)
	for ci := 0; ci < encChunks; ci++ {
		rel := fmt.Sprintf("encoder/chunk_%02d", ci)
		writeSyntheticChain(t, filepath.Join(dir, rel), chip,
			[]int{encBytes}, []int{encBytes}, reqNeNorm)
		encChunkRefs[ci] = LayerChunkRef{
			Chain:      rel + "/chain.json",
			LayerStart: ci,
			LayerCount: 1,
		}
	}
	// cross_kv (2*decLayers = 4 outputs)
	writeSyntheticChain(t, filepath.Join(dir, "cross_kv"), chip,
		[]int{encBytes}, []int{crossKBytes, crossVBytes, crossKBytes, crossVBytes}, reqNeNorm)
	// decoder chunk 0 (2 layers, packed into 1 physical input surface)
	f.decInOffsets = writeSyntheticChain(t, filepath.Join(dir, "decoder/chunk_00"), chip,
		[]int{
			xDecBytes, maskBytes,
			selfKVBytes, selfKVBytes, crossKBytes, crossVBytes,
			selfKVBytes, selfKVBytes, crossKBytes, crossVBytes,
		},
		[]int{xDecBytes, selfKVNewBytes, selfKVNewBytes, selfKVNewBytes, selfKVNewBytes},
		reqNeNorm,
	)
	// final_norm
	writeSyntheticChain(t, filepath.Join(dir, "final_norm"), chip,
		[]int{xDecBytes}, []int{xDecBytes}, reqNeNorm)
	// lm_head chunks (6 + 6 = 12 vocab)
	writeSyntheticChain(t, filepath.Join(dir, "lm_head/chunk_00"), chip,
		[]int{xDecBytes}, []int{SurfSpan(6, 1, 1)}, reqNeNorm)
	writeSyntheticChain(t, filepath.Join(dir, "lm_head/chunk_01"), chip,
		[]int{xDecBytes}, []int{SurfSpan(6, 1, 1)}, reqNeNorm)

	manifest := WhisperManifest{
		Version:               1,
		Arch:                  "whisper",
		ModelName:             "test-whisper-tiny",
		Target:                "h17",
		Quant:                 "fp16",
		LMHeadQuant:           "fp16",
		DModel:                f.dModel,
		NumMelBins:            f.nMels,
		MaxSourcePositions:    f.sLen,
		MaxTargetPositions:    f.ctxLen,
		EncoderLayers:         f.encLayers,
		DecoderLayers:         f.decLayers,
		EncoderAttentionHeads: f.nHeads,
		DecoderAttentionHeads: f.nHeads,
		HeadDim:               f.headDim,
		VocabSize:             f.vocabSize,
		MaskValue:             -1000.0,
		DecoderStartTokenID:   f.sotID,
		BOSTokenID:            f.eosID,
		EOSTokenID:            f.eosID,
		EmbedPath:             "embed.bin",
		DecPosEmbedPath:       "dec_pos_embed.bin",
		EncPosEmbedPath:       "enc_pos_embed.bin",
		TokenizerPath:         "tokenizer.json",
		EncoderStemChain:      "encoder_stem/chain.json",
		EncoderChunks:         encChunkRefs,
		CrossKVChain:          "cross_kv/chain.json",
		DecoderChunks: []LayerChunkRef{
			{Chain: "decoder/chunk_00/chain.json", LayerStart: 0, LayerCount: 2},
		},
		FinalNormChain: "final_norm/chain.json",
		LMHeadChunks: []LmHeadChunkRef{
			{Chain: "lm_head/chunk_00/chain.json", VocabStart: 0, VocabCount: 6},
			{Chain: "lm_head/chunk_01/chain.json", VocabStart: 6, VocabCount: 6},
		},
	}
	mRaw, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "whisper.json"), mRaw, 0o644); err != nil {
		t.Fatal(err)
	}
	return f
}

func TestParseWhisperManifestValidation(t *testing.T) {
	f := createTinyWhisperFixture(t, ane.ChipH17, true, false)
	m, err := LoadWhisperManifest(f.dir)
	if err != nil {
		t.Fatalf("LoadWhisperManifest failed: %v", err)
	}
	if m.DModel != f.dModel || m.VocabSize != f.vocabSize {
		t.Fatalf("unexpected manifest values: %+v", m)
	}

	// Unknown field must be rejected (DisallowUnknownFields).
	raw, _ := os.ReadFile(filepath.Join(f.dir, "whisper.json"))
	bad := strings.Replace(string(raw), `"arch": "whisper",`, `"arch": "whisper", "bogus_field": 1,`, 1)
	if _, err := ParseWhisperManifest([]byte(bad), f.dir); err == nil {
		t.Fatal("expected error for unknown JSON field")
	}

	// Non-contiguous encoder chunks must be rejected.
	mBad := *m
	mBad.EncoderChunks = []LayerChunkRef{{Chain: "encoder/chunk_00/chain.json", LayerStart: 1, LayerCount: 1}}
	if err := mBad.Validate(); err == nil {
		t.Fatal("expected error for non-contiguous encoder_chunks")
	}
}

func TestWhisperEngineFullFlowResetAndSuppress(t *testing.T) {
	f := createTinyWhisperFixture(t, ane.ChipH17, true, true)

	encBytes := SurfSpan(f.dModel, 1, f.sLen)
	xDecBytes := SurfSpan(f.dModel, 1, 1)
	selfKVNewBytes := SurfSpan(f.nHeads, 1, f.headDim)
	crossKBytes := SurfSpan(f.nHeads, f.headDim, f.sLen)
	crossVBytes := SurfSpan(f.nHeads, f.sLen, f.headDim)

	var seenCrossKFirst uint16
	var seenSelfKVOnSecondCall uint16
	var seenSelfKVAtStep0 []uint16
	var decStepInUtterance int
	var seenDecX []float32

	// Stage load order: 0=stem, 1=enc0, 2=enc1, 3=cross_kv, 4=dec0, 5=final_norm, 6=lm0, 7=lm1
	tr := newTrackingMockTransport(ane.ChipH17, func(stageIdx int, inputs [][]byte, stageCall int) []byte {
		switch stageIdx {
		case 0: // encoder_stem: read mel[0,0] + pos[0,0], emit -0.0 in slot [0,1] to verify canonicalization!
			mel0 := fp16.ToFloat32(binary.LittleEndian.Uint16(inputs[0][0:2]))
			pos0 := fp16.ToFloat32(binary.LittleEndian.Uint16(inputs[1][0:2]))
			out := make([]byte, encBytes)
			binary.LittleEndian.PutUint16(out[0:2], fp16.FromFloat32(mel0+pos0))
			binary.LittleEndian.PutUint16(out[2:4], fp16.NegZero) // downstream must canonicalize!
			return out
		case 1, 2: // encoder chunks: pass through + 1.0 in [0,0]
			v := fp16.ToFloat32(binary.LittleEndian.Uint16(inputs[0][0:2]))
			out := make([]byte, encBytes)
			binary.LittleEndian.PutUint16(out[0:2], fp16.FromFloat32(v+1.0))
			return out
		case 3: // cross_kv: write enc[0,0] into cross_k_0[0,0,0] and -0.0 into [0,0,1]
			v := fp16.ToFloat32(binary.LittleEndian.Uint16(inputs[0][0:2]))
			total := 2 * (crossKBytes + crossVBytes)
			out := make([]byte, total)
			binary.LittleEndian.PutUint16(out[0:2], fp16.FromFloat32(v))
			binary.LittleEndian.PutUint16(out[2:4], fp16.NegZero)
			return out
		case 4: // decoder chunk 0 (packed single physical input surface)
			packed := inputs[0]
			x0 := fp16.ToFloat32(binary.LittleEndian.Uint16(packed[f.decInOffsets[0] : f.decInOffsets[0]+2]))
			seenDecX = append(seenDecX, x0)
			seenCrossKFirst = binary.LittleEndian.Uint16(packed[f.decInOffsets[4] : f.decInOffsets[4]+2])
			slot0KV := binary.LittleEndian.Uint16(packed[f.decInOffsets[2] : f.decInOffsets[2]+2])
			if decStepInUtterance == 0 {
				seenSelfKVAtStep0 = append(seenSelfKVAtStep0, slot0KV)
			}
			// Check self_k_cache slot 0 on second call of first utterance
			if stageCall == 1 {
				seenSelfKVOnSecondCall = slot0KV
			}
			decStepInUtterance++
			// Emit y[0]=x0, self_k_new_0[0,0,0] = float(stageCall+1) + -0.0 at [0,0,1]
			out := make([]byte, xDecBytes+4*selfKVNewBytes)
			binary.LittleEndian.PutUint16(out[0:2], fp16.FromFloat32(x0))
			binary.LittleEndian.PutUint16(out[xDecBytes:xDecBytes+2], fp16.FromFloat32(float32(stageCall+1)))
			binary.LittleEndian.PutUint16(out[xDecBytes+2:xDecBytes+4], fp16.NegZero)
			return out
		case 5: // final_norm: identity
			out := make([]byte, xDecBytes)
			copy(out, inputs[0])
			return out
		case 6: // lm_head chunk 0 (vocab 0..5):
			// On step 0 (prompt ended at pos=3, x0 = float(noTsID+1)+0.75 = 12.75):
			// Make suppressID (2) highest = 9.0, beginSupID (3) = 8.0, helloID (0) = 5.0 -> suppression must pick helloID (0)!
			// On step 1 (token helloID at pos=4, x0 = 1.0 + 1.0 = 2.0):
			// Make suppressID (2) = 9.0, worldID (1) = 6.0 -> suppression picks worldID (1)!
			// On step 2 (token worldID at pos=5, x0 = 2.0 + 1.25 = 3.25):
			// Low scores so chunk 1's eosID (7) wins!
			x0 := fp16.ToFloat32(binary.LittleEndian.Uint16(inputs[0][0:2]))
			out := make([]byte, SurfSpan(6, 1, 1))
			switch {
			case math.Abs(float64(x0-12.75)) < 0.05:
				binary.LittleEndian.PutUint16(out[f.helloID*RowAlignBytes:], fp16.FromFloat32(5.0))
				binary.LittleEndian.PutUint16(out[f.suppressID*RowAlignBytes:], fp16.FromFloat32(9.0))
				binary.LittleEndian.PutUint16(out[f.beginSupID*RowAlignBytes:], fp16.FromFloat32(8.0))
			case math.Abs(float64(x0-2.0)) < 0.05:
				binary.LittleEndian.PutUint16(out[f.worldID*RowAlignBytes:], fp16.FromFloat32(6.0))
				binary.LittleEndian.PutUint16(out[f.suppressID*RowAlignBytes:], fp16.FromFloat32(9.0))
			}
			return out
		case 7: // lm_head chunk 1 (vocab 6..11, eosID=7 is index 1):
			x0 := fp16.ToFloat32(binary.LittleEndian.Uint16(inputs[0][0:2]))
			out := make([]byte, SurfSpan(6, 1, 1))
			if math.Abs(float64(x0-12.75)) < 0.05 {
				// eosID has high score 8.5 at step 0, but begin_suppress_tokens suppresses it!
				binary.LittleEndian.PutUint16(out[(f.eosID-6)*RowAlignBytes:], fp16.FromFloat32(8.5))
			} else if math.Abs(float64(x0-3.25)) < 0.05 {
				binary.LittleEndian.PutUint16(out[(f.eosID-6)*RowAlignBytes:], fp16.FromFloat32(7.0))
			}
			return out
		default:
			panic(fmt.Sprintf("unexpected stage %d", stageIdx))
		}
	})

	eng, err := OpenWhisperEngine(tr, f.dir, EngineOptions{InPlace: true})
	if err != nil {
		t.Fatalf("OpenWhisperEngine failed: %v", err)
	}

	// Build synthetic mel containing -0.0 to verify PackMelSurface canonicalization.
	mel := make([]float32, f.nMels*2*f.sLen)
	mel[0] = 2.0
	mel[1] = float32(math.Copysign(0, -1)) // -0.0

	var streamed strings.Builder
	res, err := eng.TranscribeMel(mel, TranscribeConfig{Lang: "en", Task: "transcribe"}, func(_ int32, chunk string) {
		streamed.WriteString(chunk)
	})
	if err != nil {
		t.Fatalf("TranscribeMel failed: %v", err)
	}

	wantPrompt := []int32{f.sotID, f.enID, f.transcID, f.noTsID}
	if !reflect.DeepEqual(res.PromptTokens, wantPrompt) {
		t.Fatalf("PromptTokens=%v, want %v", res.PromptTokens, wantPrompt)
	}
	wantGen := []int32{f.helloID, f.worldID}
	if !reflect.DeepEqual(res.GeneratedTokens, wantGen) {
		t.Fatalf("GeneratedTokens=%v, want %v", res.GeneratedTokens, wantGen)
	}
	if res.Text != "Hello world" || streamed.String() != "Hello world" {
		t.Fatalf("Text=%q streamed=%q, want \"Hello world\"", res.Text, streamed.String())
	}
	if res.StopReason != "eos" {
		t.Fatalf("StopReason=%q, want \"eos\"", res.StopReason)
	}

	// Verify encoder -> cross_kv -> decoder data flow: mel[0](2.0) + pos(0.5) + enc0(1.0) + enc1(1.0) = 4.5
	if got := fp16.ToFloat32(seenCrossKFirst); math.Abs(float64(got-4.5)) > 1e-3 {
		t.Fatalf("decoder cross_k_0[0] = %v, want 4.5", got)
	}
	// Verify self-KV slot 0 was written after call 0 and visible on call 1
	if got := fp16.ToFloat32(seenSelfKVOnSecondCall); math.Abs(float64(got-1.0)) > 1e-3 {
		t.Fatalf("decoder self_k_cache slot 0 on call 1 = %v, want 1.0", got)
	}
	// Verify raw Step0Logits preserved pre-suppression score 9.0 at suppressID
	if got := eng.Step0Logits()[f.suppressID]; math.Abs(float64(got-9.0)) > 1e-3 {
		t.Fatalf("Step0Logits[suppressID] = %v, want 9.0", got)
	}

	// Verify --no-suppress disables suppression (picks suppressID=2 at step 0).
	decStepInUtterance = 0
	resNoSup, err := eng.TranscribeMel(mel, TranscribeConfig{
		Lang:       "en",
		Task:       "transcribe",
		NoSuppress: true,
		MaxTokens:  1,
	}, nil)
	if err != nil {
		t.Fatalf("TranscribeMel(NoSuppress) failed: %v", err)
	}
	if !reflect.DeepEqual(resNoSup.GeneratedTokens, []int32{f.suppressID}) {
		t.Fatalf("NoSuppress GeneratedTokens=%v, want [%d]", resNoSup.GeneratedTokens, f.suppressID)
	}
	if resNoSup.StopReason != "max_tokens" {
		t.Fatalf("NoSuppress StopReason=%q, want \"max_tokens\"", resNoSup.StopReason)
	}

	// Verify second utterance Reset() zeroes self_k_cache at step 0 and produces identical transcription.
	decStepInUtterance = 0
	res2, err := eng.TranscribeMel(mel, TranscribeConfig{Lang: "en", Task: "transcribe"}, nil)
	if err != nil {
		t.Fatalf("second TranscribeMel failed: %v", err)
	}
	if res2.Text != "Hello world" || !reflect.DeepEqual(res2.GeneratedTokens, wantGen) {
		t.Fatalf("second run mismatch: text=%q gen=%v", res2.Text, res2.GeneratedTokens)
	}
	if len(seenSelfKVAtStep0) != 3 {
		t.Fatalf("expected 3 utterance step-0 self_k_cache observations, got %d", len(seenSelfKVAtStep0))
	}
	for ui, v := range seenSelfKVAtStep0 {
		if v != fp16.PosZero {
			t.Fatalf("utterance %d step 0 saw non-zero self_k_cache slot 0: 0x%04x (want 0x0000 after Reset)", ui, v)
		}
	}

	// Close must be idempotent and leak 0 FDs / 0 mmaps.
	if err := eng.Close(); err != nil {
		t.Fatalf("Close failed: %v", err)
	}
	if err := eng.Close(); err != nil {
		t.Fatalf("second Close failed: %v", err)
	}
	if len(tr.openFDs) != 0 || tr.openCount != tr.closeCount {
		t.Fatalf("FD leak: openFDs=%d openCount=%d closeCount=%d", len(tr.openFDs), tr.openCount, tr.closeCount)
	}
	if len(tr.activeMmaps) != 0 || tr.mmapCount != tr.munmapCount || tr.closedBeforeUnmap != 0 {
		t.Fatalf("mmap leak: active=%d mmap=%d munmap=%d closedBeforeUnmap=%d",
			len(tr.activeMmaps), tr.mmapCount, tr.munmapCount, tr.closedBeforeUnmap)
	}
}

func TestWhisperEnginePartialLoadZeroLeaks(t *testing.T) {
	f := createTinyWhisperFixture(t, ane.ChipH17, true, false)
	// 8 total stages across the 8 chains: fail LOAD at each stage 1..8 and verify zero leaks.
	for failAt := 1; failAt <= 8; failAt++ {
		tr := newTrackingMockTransport(ane.ChipH17, nil)
		tr.failLoadAt = failAt
		eng, err := OpenWhisperEngine(tr, f.dir, EngineOptions{InPlace: true})
		if err == nil {
			_ = eng.Close()
			t.Fatalf("failAt=%d: expected OpenWhisperEngine error, got nil", failAt)
		}
		if !errors.Is(err, syscall.ENOMEM) {
			t.Fatalf("failAt=%d: expected ENOMEM, got %v", failAt, err)
		}
		if len(tr.openFDs) != 0 || tr.openCount != tr.closeCount {
			t.Fatalf("failAt=%d FD leak: openFDs=%d open=%d close=%d", failAt, len(tr.openFDs), tr.openCount, tr.closeCount)
		}
		if len(tr.activeMmaps) != 0 || tr.mmapCount != tr.munmapCount || tr.closedBeforeUnmap != 0 {
			t.Fatalf("failAt=%d mmap leak: active=%d mmap=%d munmap=%d closedBeforeUnmap=%d",
				failAt, len(tr.activeMmaps), tr.mmapCount, tr.munmapCount, tr.closedBeforeUnmap)
		}
	}
}

func TestWhisperEngineTranscribeSamplesAndWAVErrors(t *testing.T) {
	var nilEng *WhisperEngine
	if _, err := nilEng.TranscribeSamples(nil, TranscribeConfig{}, nil); err == nil {
		t.Fatal("nil (*WhisperEngine).TranscribeSamples must return error")
	}
	if _, err := nilEng.TranscribeWAV("/nonexistent.wav", TranscribeConfig{}, nil); err == nil {
		t.Fatal("nil (*WhisperEngine).TranscribeWAV must return error")
	}

	f := createTinyWhisperFixture(t, ane.ChipH17, false, false)
	tr := newTrackingMockTransport(ane.ChipH17, nil)
	eng, err := OpenWhisperEngine(tr, f.dir, EngineOptions{InPlace: true})
	if err != nil {
		t.Fatalf("OpenWhisperEngine: %v", err)
	}
	if _, err := eng.TranscribeWAV(filepath.Join(t.TempDir(), "missing.wav"), TranscribeConfig{}, nil); err == nil {
		t.Fatal("TranscribeWAV on missing file must return error")
	}
	if err := eng.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if _, err := eng.TranscribeSamples(make([]float32, 160), TranscribeConfig{}, nil); err == nil {
		t.Fatal("closed (*WhisperEngine).TranscribeSamples must return error")
	}
	assertZeroTransportLeaks(t, tr, "TranscribeSamplesAndWAVErrors")
}

func assertZeroTransportLeaks(t *testing.T, tr *trackingMockTransport, ctx string) {
	t.Helper()
	if len(tr.openFDs) != 0 || tr.openCount != tr.closeCount {
		t.Fatalf("%s FD leak: openFDs=%d open=%d close=%d", ctx, len(tr.openFDs), tr.openCount, tr.closeCount)
	}
	if len(tr.activeMmaps) != 0 || tr.mmapCount != tr.munmapCount || tr.closedBeforeUnmap != 0 {
		t.Fatalf("%s mmap leak: active=%d mmap=%d munmap=%d closedBeforeUnmap=%d",
			ctx, len(tr.activeMmaps), tr.mmapCount, tr.munmapCount, tr.closedBeforeUnmap)
	}
}

func TestWhisperEngineStopReasonsAndInvalidLogits(t *testing.T) {
	// 1. GreedyArgmax unit checks on empty, all-NaN, and all-suppressed (-Inf) slices.
	if _, err := GreedyArgmax(nil); err == nil {
		t.Fatal("GreedyArgmax(nil) must return error")
	}
	nan32 := float32(math.NaN())
	negInf := float32(math.Inf(-1))
	if _, err := GreedyArgmax([]float32{nan32, nan32}); err == nil {
		t.Fatal("GreedyArgmax(all-NaN) must return error")
	}
	if _, err := GreedyArgmax([]float32{negInf, negInf, nan32}); err == nil {
		t.Fatal("GreedyArgmax(all -Inf/NaN) must return error")
	}
	gotID, err := GreedyArgmax([]float32{negInf, -10.5, nan32, -2.0})
	if err != nil || gotID != 3 {
		t.Fatalf("GreedyArgmax valid = (%d, %v), want (3, nil)", gotID, err)
	}

	// 2. End-to-end stop reasons: "max_tokens", "ctx_limit" (at cap), "ctx_limit" (prompt fills ctx),
	// and error when all logits are suppressed or NaN.
	f := createTinyWhisperFixture(t, ane.ChipH17, false, false)
	emitNaNLogits := false
	tr := newTrackingMockTransport(ane.ChipH17, func(stageIdx int, inputs [][]byte, _ int) []byte {
		switch stageIdx {
		case 0, 1, 2:
			return make([]byte, SurfSpan(f.dModel, 1, f.sLen))
		case 3:
			return make([]byte, 2*(SurfSpan(f.nHeads, f.headDim, f.sLen)+SurfSpan(f.nHeads, f.sLen, f.headDim)))
		case 4:
			return make([]byte, SurfSpan(f.dModel, 1, 1)+4*SurfSpan(f.nHeads, 1, f.headDim))
		case 5:
			return make([]byte, SurfSpan(f.dModel, 1, 1))
		case 6, 7:
			out := make([]byte, SurfSpan(6, 1, 1))
			if emitNaNLogits {
				for v := 0; v < 6; v++ {
					binary.LittleEndian.PutUint16(out[v*RowAlignBytes:], 0x7e00) // FP16 qNaN
				}
			} else if stageIdx == 6 {
				// Always favor helloID (never emits EOS)
				binary.LittleEndian.PutUint16(out[f.helloID*RowAlignBytes:], fp16.FromFloat32(3.0))
			}
			return out
		default:
			return nil
		}
	})

	eng, err := OpenWhisperEngine(tr, f.dir, EngineOptions{InPlace: true})
	if err != nil {
		t.Fatalf("OpenWhisperEngine failed: %v", err)
	}
	defer func() {
		_ = eng.Close()
		assertZeroTransportLeaks(t, tr, "StopReasons")
	}()

	mel := make([]float32, f.nMels*2*f.sLen)

	// Case A: cfg.MaxTokens < rem (ctxLen=8, prompt=4, rem=4, MaxTokens=2) -> "max_tokens"
	resMax, err := eng.TranscribeMel(mel, TranscribeConfig{Lang: "en", Task: "transcribe", MaxTokens: 2}, nil)
	if err != nil {
		t.Fatalf("TranscribeMel(max_tokens) failed: %v", err)
	}
	if resMax.StopReason != "max_tokens" || len(resMax.GeneratedTokens) != 2 {
		t.Fatalf("Case A: stop=%q gen=%d, want max_tokens / 2", resMax.StopReason, len(resMax.GeneratedTokens))
	}

	// Case B: cfg.MaxTokens == 0 (unbounded up to ctxLen=8, prompt=4, rem=4) -> "ctx_limit"
	resCtx, err := eng.TranscribeMel(mel, TranscribeConfig{Lang: "en", Task: "transcribe", MaxTokens: 0}, nil)
	if err != nil {
		t.Fatalf("TranscribeMel(ctx_limit) failed: %v", err)
	}
	if resCtx.StopReason != "ctx_limit" || len(resCtx.GeneratedTokens) != 4 {
		t.Fatalf("Case B: stop=%q gen=%d, want ctx_limit / 4", resCtx.StopReason, len(resCtx.GeneratedTokens))
	}

	// Case C: cfg.MaxTokens >= rem (MaxTokens=10 > rem=4) -> "ctx_limit"
	resCtxOver, err := eng.TranscribeMel(mel, TranscribeConfig{Lang: "en", Task: "transcribe", MaxTokens: 10}, nil)
	if err != nil {
		t.Fatalf("TranscribeMel(ctx_limit over) failed: %v", err)
	}
	if resCtxOver.StopReason != "ctx_limit" || len(resCtxOver.GeneratedTokens) != 4 {
		t.Fatalf("Case C: stop=%q gen=%d, want ctx_limit / 4", resCtxOver.StopReason, len(resCtxOver.GeneratedTokens))
	}

	// Case D: prompt fills entire MaxTargetPositions (len(prompt) == 8) -> "ctx_limit", 0 generated
	fullPrompt := []int32{f.sotID, f.enID, f.transcID, f.noTsID, f.helloID, f.worldID, f.helloID, f.worldID}
	resFullPrompt, err := eng.TranscribeMel(mel, TranscribeConfig{PromptTokens: fullPrompt, MaxTokens: 4}, nil)
	if err != nil {
		t.Fatalf("TranscribeMel(full prompt) failed: %v", err)
	}
	if resFullPrompt.StopReason != "ctx_limit" || len(resFullPrompt.GeneratedTokens) != 0 {
		t.Fatalf("Case D: stop=%q gen=%d, want ctx_limit / 0", resFullPrompt.StopReason, len(resFullPrompt.GeneratedTokens))
	}

	// Case E: all logits NaN -> explicit error (must NOT silently emit token 0)
	emitNaNLogits = true
	if _, err := eng.TranscribeMel(mel, TranscribeConfig{Lang: "en", Task: "transcribe", MaxTokens: 1}, nil); err == nil {
		t.Fatal("expected error when all logits are NaN")
	}
	emitNaNLogits = false

	// Case F: all logits suppressed via generation_config.json -> explicit error
	origSup := eng.genCfg.SuppressTokens
	allIDs := make([]int32, f.vocabSize)
	for i := range allIDs {
		allIDs[i] = int32(i)
	}
	eng.genCfg.SuppressTokens = allIDs
	if _, err := eng.TranscribeMel(mel, TranscribeConfig{Lang: "en", Task: "transcribe", MaxTokens: 1}, nil); err == nil {
		t.Fatal("expected error when all logits are suppressed")
	}
	eng.genCfg.SuppressTokens = origSup
}

func TestWhisperEnginePhaseSwapAndStreamEncodeENOSPC(t *testing.T) {
	// Test all three residency regimes across TWO distinct utterances (mel1 != mel2),
	// verifying updated cross_k, zeroed self_k_cache on utterance 2 step 0, and 0 leaks:
	//   1. resident: 2 enc chunks (4 enc + 4 dec = 8 stages), unlimited slots
	//   2. phase_swap: 2 enc chunks (4 enc + 4 dec), maxLoaded = 4 (encode fits, decode triggers phase swap)
	//   3. natural_stream_encode: 3 enc chunks (5 enc + 4 dec), maxLoaded = 4
	//      (OpenWhisperEngine naturally hits ENOSPC inside loadEncodeChains(), rolls back
	//      with 0 leaks, sets streamEncode=true && !encodeLoaded, and runs encodeMelStreaming!)
	for _, tc := range []struct {
		name          string
		encChunks     int
		maxLoaded     int
		wantPhaseSwap bool
		wantStreamEnc bool
		wantEncLoaded bool
	}{
		{"resident_two_utterances", 2, 0, false, false, true},
		{"phase_swap_two_utterances", 2, 4, true, false, true},
		{"natural_stream_encode_two_utterances", 3, 4, true, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := createWhisperFixture(t, ane.ChipH17, tc.encChunks, true, false)

			encBytes := SurfSpan(f.dModel, 1, f.sLen)
			xDecBytes := SurfSpan(f.dModel, 1, 1)
			selfKVNewBytes := SurfSpan(f.nHeads, 1, f.headDim)
			crossKBytes := SurfSpan(f.nHeads, f.headDim, f.sLen)
			crossVBytes := SurfSpan(f.nHeads, f.sLen, f.headDim)

			stemHWX, _ := os.ReadFile(filepath.Join(f.dir, "encoder_stem/stage_00.hwx"))
			enc0HWX, _ := os.ReadFile(filepath.Join(f.dir, "encoder/chunk_00/stage_00.hwx"))
			crossHWX, _ := os.ReadFile(filepath.Join(f.dir, "cross_kv/stage_00.hwx"))
			dec0HWX, _ := os.ReadFile(filepath.Join(f.dir, "decoder/chunk_00/stage_00.hwx"))
			fnHWX, _ := os.ReadFile(filepath.Join(f.dir, "final_norm/stage_00.hwx"))
			lm0HWX, _ := os.ReadFile(filepath.Join(f.dir, "lm_head/chunk_00/stage_00.hwx"))

			var sawCrossK float32
			var decCallInUtt int
			var step0SelfKV uint16
			var step1SelfKV uint16

			tr := newTrackingMockTransport(ane.ChipH17, nil)
			tr.maxLoadedPrograms = tc.maxLoaded
			tr.hwxCompute = func(hwx []byte, inputs [][]byte) []byte {
				switch {
				case bytes.Equal(hwx, stemHWX):
					mel0 := fp16.ToFloat32(binary.LittleEndian.Uint16(inputs[0][0:2]))
					out := make([]byte, encBytes)
					binary.LittleEndian.PutUint16(out[0:2], fp16.FromFloat32(mel0+1.0))
					return out
				case bytes.Equal(hwx, enc0HWX):
					v := fp16.ToFloat32(binary.LittleEndian.Uint16(inputs[0][0:2]))
					out := make([]byte, encBytes)
					binary.LittleEndian.PutUint16(out[0:2], fp16.FromFloat32(v+1.0))
					return out
				case bytes.Equal(hwx, crossHWX):
					v := fp16.ToFloat32(binary.LittleEndian.Uint16(inputs[0][0:2]))
					out := make([]byte, 2*(crossKBytes+crossVBytes))
					binary.LittleEndian.PutUint16(out[0:2], fp16.FromFloat32(v))
					return out
				case bytes.Equal(hwx, dec0HWX):
					packed := inputs[0]
					sawCrossK = fp16.ToFloat32(binary.LittleEndian.Uint16(packed[f.decInOffsets[4] : f.decInOffsets[4]+2]))
					slot0KV := binary.LittleEndian.Uint16(packed[f.decInOffsets[2] : f.decInOffsets[2]+2])
					if decCallInUtt == 0 {
						step0SelfKV = slot0KV
					} else if decCallInUtt == 1 {
						step1SelfKV = slot0KV
					}
					decCallInUtt++
					out := make([]byte, xDecBytes+4*selfKVNewBytes)
					copy(out[:xDecBytes], packed[f.decInOffsets[0]:f.decInOffsets[0]+xDecBytes])
					// Write non-zero self_k_new_0[0] = 2.5 so Reset() on utterance 2 is genuinely verified!
					binary.LittleEndian.PutUint16(out[xDecBytes:xDecBytes+2], fp16.FromFloat32(2.5))
					return out
				case bytes.Equal(hwx, fnHWX):
					out := make([]byte, xDecBytes)
					copy(out, inputs[0])
					return out
				case bytes.Equal(hwx, lm0HWX):
					out := make([]byte, SurfSpan(6, 1, 1))
					binary.LittleEndian.PutUint16(out[f.helloID*RowAlignBytes:], fp16.FromFloat32(4.0))
					return out
				default:
					return make([]byte, SurfSpan(6, 1, 1))
				}
			}

			eng, err := OpenWhisperEngine(tr, f.dir, EngineOptions{InPlace: true})
			if err != nil {
				t.Fatalf("OpenWhisperEngine failed: %v", err)
			}
			if eng.phaseSwapped != tc.wantPhaseSwap || eng.streamEncode != tc.wantStreamEnc || eng.encodeLoaded != tc.wantEncLoaded {
				t.Fatalf("post-Open state: phaseSwapped=%v streamEncode=%v encodeLoaded=%v; want (%v, %v, %v)",
					eng.phaseSwapped, eng.streamEncode, eng.encodeLoaded,
					tc.wantPhaseSwap, tc.wantStreamEnc, tc.wantEncLoaded)
			}

			// Utterance 1 (mel1[0] = 2.0) -> expected cross_k = 2.0 + 1.0 (stem) + encChunks * 1.0
			mel1 := make([]float32, f.nMels*2*f.sLen)
			mel1[0] = 2.0
			decCallInUtt = 0
			res1, err := eng.TranscribeMel(mel1, TranscribeConfig{Lang: "en", Task: "transcribe", MaxTokens: 1}, nil)
			if err != nil {
				t.Fatalf("utterance 1 TranscribeMel failed: %v", err)
			}
			if res1.Text != "Hello" {
				t.Fatalf("utterance 1 Text=%q, want \"Hello\"", res1.Text)
			}
			wantCK1 := float32(2.0 + 1.0 + float64(tc.encChunks))
			if math.Abs(float64(sawCrossK-wantCK1)) > 1e-3 {
				t.Fatalf("utterance 1 cross_k=%v, want %v", sawCrossK, wantCK1)
			}
			if step0SelfKV != fp16.PosZero {
				t.Fatalf("utterance 1 step 0 self_k_cache=0x%04x, want 0x0000", step0SelfKV)
			}
			if got := fp16.ToFloat32(step1SelfKV); math.Abs(float64(got-2.5)) > 1e-3 {
				t.Fatalf("utterance 1 step 1 self_k_cache=%v, want 2.5", got)
			}

			// Utterance 2 (distinct mel2[0] = 5.0) -> cross_k must update AND self_k_cache must be 0 at step 0!
			mel2 := make([]float32, f.nMels*2*f.sLen)
			mel2[0] = 5.0
			decCallInUtt = 0
			step0SelfKV = 0xFFFF
			step1SelfKV = 0
			res2, err := eng.TranscribeMel(mel2, TranscribeConfig{Lang: "en", Task: "transcribe", MaxTokens: 1}, nil)
			if err != nil {
				t.Fatalf("utterance 2 TranscribeMel failed: %v", err)
			}
			if res2.Text != "Hello" {
				t.Fatalf("utterance 2 Text=%q, want \"Hello\"", res2.Text)
			}
			wantCK2 := float32(5.0 + 1.0 + float64(tc.encChunks))
			if math.Abs(float64(sawCrossK-wantCK2)) > 1e-3 {
				t.Fatalf("utterance 2 cross_k=%v, want %v (stale cross-KV?)", sawCrossK, wantCK2)
			}
			if step0SelfKV != fp16.PosZero {
				t.Fatalf("utterance 2 step 0 self_k_cache=0x%04x, want 0x0000 after Reset", step0SelfKV)
			}
			if got := fp16.ToFloat32(step1SelfKV); math.Abs(float64(got-2.5)) > 1e-3 {
				t.Fatalf("utterance 2 step 1 self_k_cache=%v, want 2.5", got)
			}

			if err := eng.Close(); err != nil {
				t.Fatalf("Close failed: %v", err)
			}
			assertZeroTransportLeaks(t, tr, tc.name)
		})
	}
}

func TestWhisperEngineStreamEncodeMidFailureZeroLeaks(t *testing.T) {
	// 3 encoder chunks (5 encode stages) under maxLoaded=4 naturally enters streamEncode=true
	// during OpenWhisperEngine (consuming 5 loadCalls: 4 OK + 5th ENOSPC -> rollback).
	// Then during TranscribeMel's encodeMelStreaming, inject EIO at:
	//   - stem (load #6), enc_chunk[0] (#7), enc_chunk[1] (#8), enc_chunk[2] (#9), cross_kv (#10)
	// and verify every failure returns EIO and leaves 0 leaked FDs / 0 leaked mmaps.
	f := createWhisperFixture(t, ane.ChipH17, 3, true, false)
	encBytes := SurfSpan(f.dModel, 1, f.sLen)
	crossKBytes := SurfSpan(f.nHeads, f.headDim, f.sLen)
	crossVBytes := SurfSpan(f.nHeads, f.sLen, f.headDim)
	crossHWX, _ := os.ReadFile(filepath.Join(f.dir, "cross_kv/stage_00.hwx"))

	for _, failStep := range []struct {
		label      string
		failLoadAt int // offset after OpenWhisperEngine's 5 load attempts
	}{
		{"encoder_stem", 6},
		{"encoder_chunks[0]", 7},
		{"encoder_chunks[1]", 8},
		{"encoder_chunks[2]", 9},
		{"cross_kv", 10},
	} {
		t.Run(failStep.label, func(t *testing.T) {
			tr := newTrackingMockTransport(ane.ChipH17, nil)
			tr.maxLoadedPrograms = 4
			tr.hwxCompute = func(hwx []byte, _ [][]byte) []byte {
				if bytes.Equal(hwx, crossHWX) {
					return make([]byte, 2*(crossKBytes+crossVBytes))
				}
				return make([]byte, encBytes)
			}

			eng, err := OpenWhisperEngine(tr, f.dir, EngineOptions{InPlace: true})
			if err != nil {
				t.Fatalf("OpenWhisperEngine failed: %v", err)
			}
			if !eng.streamEncode || eng.encodeLoaded {
				t.Fatalf("expected streamEncode=true && encodeLoaded=false, got (%v, %v)", eng.streamEncode, eng.encodeLoaded)
			}
			// Inject EIO on the target streaming chain load.
			tr.failLoadAt = failStep.failLoadAt
			tr.failLoadErr = syscall.EIO

			mel := make([]float32, f.nMels*2*f.sLen)
			_, err = eng.TranscribeMel(mel, TranscribeConfig{Lang: "en", Task: "transcribe", MaxTokens: 1}, nil)
			if !errors.Is(err, syscall.EIO) {
				t.Fatalf("%s: expected EIO, got %v", failStep.label, err)
			}
			if err := eng.Close(); err != nil {
				t.Fatalf("Close failed: %v", err)
			}
			assertZeroTransportLeaks(t, tr, failStep.label)
		})
	}
}

func TestWhisperV3TurboSpecialTokensAndPromptResolution(t *testing.T) {
	// Build a minimal Whisper v3-turbo tokenizer.json (vocab=51866) with the +1 shifted
	// post-<|yue|> special tokens, and a Whisper v1/v2 tokenizer.json (vocab=51865) to
	// verify both dynamic tokenizer resolution and generation_config.json parity.
	buildTok := func(t *testing.T, added []map[string]any) *tokenizer.Tokenizer {
		t.Helper()
		tokDoc := map[string]any{
			"version":       "1.0",
			"added_tokens":  added,
			"pre_tokenizer": map[string]any{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
			"decoder":       map[string]any{"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
			"model": map[string]any{
				"type":   "BPE",
				"vocab":  map[string]int{"!": 0, "a": 1},
				"merges": []string{},
			},
		}
		raw, err := json.Marshal(tokDoc)
		if err != nil {
			t.Fatal(err)
		}
		p := filepath.Join(t.TempDir(), "tokenizer.json")
		if err := os.WriteFile(p, raw, 0o644); err != nil {
			t.Fatal(err)
		}
		tok, err := tokenizer.Load(p)
		if err != nil {
			t.Fatalf("tokenizer.Load failed: %v", err)
		}
		return tok
	}

	v3Tok := buildTok(t, []map[string]any{
		{"id": 50257, "content": "<|endoftext|>", "special": true},
		{"id": 50258, "content": "<|startoftranscript|>", "special": true},
		{"id": 50259, "content": "<|en|>", "special": true},
		{"id": 50261, "content": "<|de|>", "special": true},
		{"id": 50262, "content": "<|es|>", "special": true},
		{"id": 50265, "content": "<|fr|>", "special": true},
		{"id": 50269, "content": "<|pl|>", "special": true},
		{"id": 50358, "content": "<|yue|>", "special": true},
		{"id": 50359, "content": "<|translate|>", "special": true},
		{"id": 50360, "content": "<|transcribe|>", "special": true},
		{"id": 50361, "content": "<|startoflm|>", "special": true},
		{"id": 50362, "content": "<|startofprev|>", "special": true},
		{"id": 50363, "content": "<|nospeech|>", "special": true},
		{"id": 50364, "content": "<|notimestamps|>", "special": true},
		{"id": 50365, "content": "<|0.00|>", "special": false},
		{"id": 51865, "content": "<|30.00|>", "special": false},
	})
	if v3Tok.VocabSize() != 51866 {
		t.Fatalf("v3Tok.VocabSize()=%d, want 51866", v3Tok.VocabSize())
	}

	isMulti := true
	v3NoTs := int32(50364)
	v3GenCfg := &GenerationConfig{
		IsMultilingual: &isMulti,
		LangToID: map[string]int32{
			"<|en|>":  50259,
			"<|de|>":  50261,
			"<|es|>":  50262,
			"<|fr|>":  50265,
			"<|pl|>":  50269,
			"<|yue|>": 50358,
		},
		TaskToID: map[string]int32{
			"translate":  50359,
			"transcribe": 50360,
		},
		NoTimestampsTokenID: &v3NoTs,
	}
	v3Manifest := &WhisperManifest{
		DecoderStartTokenID: 50258,
		BOSTokenID:          50257,
		EOSTokenID:          50257,
		VocabSize:           51866,
	}

	for _, mode := range []struct {
		name   string
		genCfg *GenerationConfig
	}{
		{"with_generation_config", v3GenCfg},
		{"dynamic_tokenizer_fallback", nil},
	} {
		t.Run(mode.name, func(t *testing.T) {
			eng := &WhisperEngine{
				manifest: v3Manifest,
				genCfg:   mode.genCfg,
				tok:      v3Tok,
			}
			cases := []struct {
				lang string
				task string
				ts   bool
				want []int32
			}{
				{"", "", false, []int32{50258, 50259, 50360, 50364}},
				{"en", "transcribe", false, []int32{50258, 50259, 50360, 50364}},
				{"fr", "transcribe", false, []int32{50258, 50265, 50360, 50364}},
				{"pl", "transcribe", false, []int32{50258, 50269, 50360, 50364}},
				{"de", "translate", false, []int32{50258, 50261, 50359, 50364}},
				{"yue", "transcribe", false, []int32{50258, 50358, 50360, 50364}},
				{"  FR ", " TRANSLATE ", true, []int32{50258, 50265, 50359}},
				{"<|es|>", "<|transcribe|>", false, []int32{50258, 50262, 50360, 50364}},
			}
			for _, tc := range cases {
				got, err := eng.BuildDefaultPromptTokens(tc.lang, tc.task, tc.ts)
				if err != nil {
					t.Fatalf("BuildDefaultPromptTokens(%q,%q,%v) failed: %v", tc.lang, tc.task, tc.ts, err)
				}
				if !reflect.DeepEqual(got, tc.want) {
					t.Fatalf("BuildDefaultPromptTokens(%q,%q,%v) = %v, want %v", tc.lang, tc.task, tc.ts, got, tc.want)
				}
			}
			for _, badLang := range []string{"xx", "<|en", "en|>", "<|>", "<||>", "<|<|en|>", "<|en|>|>"} {
				if _, err := eng.BuildDefaultPromptTokens(badLang, "transcribe", false); err == nil {
					t.Fatalf("expected error for invalid language %q", badLang)
				}
			}
			if mode.genCfg != nil {
				for _, ctrlTok := range []string{
					"transcribe", "<|transcribe|>", "translate", "<|translate|>",
					"notimestamps", "<|notimestamps|>", "nospeech", "startoftranscript", "endoftext",
				} {
					if _, err := eng.BuildDefaultPromptTokens(ctrlTok, "transcribe", false); err == nil {
						t.Fatalf("expected LangToID lookup to reject non-language control token %q", ctrlTok)
					}
				}
			}
			for _, badTask := range []string{
				"unknown", "notimestamps", "en", "<|en|>",
				"<|transcribe", "transcribe|>", "<|translate", "translate|>", "<|>", "<||>",
			} {
				if _, err := eng.BuildDefaultPromptTokens("en", badTask, false); err == nil {
					t.Fatalf("expected error for invalid task %q", badTask)
				}
			}
		})
	}

	// Verify 100% backward compatibility with Whisper v1/v2 (vocab=51865, no <|yue|>).
	v2Tok := buildTok(t, []map[string]any{
		{"id": 50257, "content": "<|endoftext|>", "special": true},
		{"id": 50258, "content": "<|startoftranscript|>", "special": true},
		{"id": 50259, "content": "<|en|>", "special": true},
		{"id": 50358, "content": "<|translate|>", "special": true},
		{"id": 50359, "content": "<|transcribe|>", "special": true},
		{"id": 50363, "content": "<|notimestamps|>", "special": true},
		{"id": 51864, "content": "<|30.00|>", "special": false},
	})
	v2Eng := &WhisperEngine{
		manifest: &WhisperManifest{DecoderStartTokenID: 50258, BOSTokenID: 50257, EOSTokenID: 50257, VocabSize: 51865},
		tok:      v2Tok,
	}
	gotV2, err := v2Eng.BuildDefaultPromptTokens("en", "transcribe", false)
	if err != nil {
		t.Fatalf("v2 BuildDefaultPromptTokens failed: %v", err)
	}
	wantV2 := []int32{50258, 50259, 50359, 50363}
	if !reflect.DeepEqual(gotV2, wantV2) {
		t.Fatalf("v2 prompt = %v, want %v", gotV2, wantV2)
	}
	if _, err := v2Eng.BuildDefaultPromptTokens("yue", "transcribe", false); err == nil {
		t.Fatal("expected v2 tokenizer to reject <|yue|>")
	}
}

func TestWhisperV3TurboManifestValidation(t *testing.T) {
	encChunks := make([]LayerChunkRef, 32)
	for i := range encChunks {
		encChunks[i] = LayerChunkRef{
			Chain:      fmt.Sprintf("encoder/chunk_%02d/chain.json", i),
			LayerStart: i,
			LayerCount: 1,
		}
	}
	decChunks := make([]LayerChunkRef, 4)
	for i := range decChunks {
		decChunks[i] = LayerChunkRef{
			Chain:      fmt.Sprintf("decoder/chunk_%02d/chain.json", i),
			LayerStart: i,
			LayerCount: 1,
		}
	}
	m := WhisperManifest{
		Version:               WhisperManifestVersion,
		Arch:                  "whisper",
		ModelName:             "openai/whisper-large-v3-turbo",
		Target:                "h17",
		Quant:                 "fp16",
		EncoderQuant:          "fp16",
		DecoderQuant:          "fp16",
		LMHeadQuant:           "fp16",
		DModel:                1280,
		NumMelBins:            128,
		MaxSourcePositions:    1500,
		MaxTargetPositions:    448,
		EncoderLayers:         32,
		DecoderLayers:         4,
		EncoderAttentionHeads: 20,
		DecoderAttentionHeads: 20,
		HeadDim:               64,
		EncoderFFNDim:         5120,
		DecoderFFNDim:         5120,
		VocabSize:             51866,
		MaskValue:             -1000.0,
		LNPrescale:            0.0625,
		DecoderLNPrescale:     1.0,
		DecoderStartTokenID:   50258,
		BOSTokenID:            50257,
		EOSTokenID:            50257,
		EmbedPath:             "embed.bin",
		DecPosEmbedPath:       "dec_pos_embed.bin",
		EncPosEmbedPath:       "enc_pos_embed.bin",
		TokenizerPath:         "tokenizer.json",
		GenerationConfigPath:  "generation_config.json",
		EncoderStemChain:      "encoder_stem/chain.json",
		EncoderChunks:         encChunks,
		CrossKVChain:          "cross_kv/chain.json",
		DecoderChunks:         decChunks,
		FinalNormChain:        "final_norm/chain.json",
		LMHeadChunks: []LmHeadChunkRef{
			{Chain: "lm_head/chunk_00/chain.json", VocabStart: 0, VocabCount: 25933},
			{Chain: "lm_head/chunk_01/chain.json", VocabStart: 25933, VocabCount: 25933},
		},
	}
	raw, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	parsed, err := ParseWhisperManifest(raw, "/tmp/v3t")
	if err != nil {
		t.Fatalf("ParseWhisperManifest(v3-turbo) failed: %v", err)
	}
	if parsed.NumMelBins != 128 || parsed.VocabSize != 51866 || parsed.EncoderLayers != 32 || parsed.DecoderLayers != 4 {
		t.Fatalf("parsed v3-turbo dims mismatch: %+v", parsed)
	}
	if parsed.DecoderLNPrescale != 1.0 || parsed.GenerationConfigPath != "generation_config.json" {
		t.Fatalf("parsed v3-turbo optional fields mismatch: %+v", parsed)
	}

	// Legacy M13 manifests omit ln_prescale and decoder_ln_prescale (both zero): must remain valid.
	legacy := m
	legacy.LNPrescale = 0
	legacy.DecoderLNPrescale = 0
	if err := legacy.Validate(); err != nil {
		t.Fatalf("expected zero prescales (legacy M13 manifest) to validate, got: %v", err)
	}

	// Reject negative, NaN, and ±Inf prescales for both LNPrescale and DecoderLNPrescale.
	badPrescales := []struct {
		name string
		val  float32
	}{
		{"negative", -0.0625},
		{"nan", float32(math.NaN())},
		{"pos_inf", float32(math.Inf(1))},
		{"neg_inf", float32(math.Inf(-1))},
	}
	for _, tc := range badPrescales {
		badEnc := m
		badEnc.LNPrescale = tc.val
		if err := badEnc.Validate(); err == nil {
			t.Fatalf("Validate() accepted invalid LNPrescale (%s=%v)", tc.name, tc.val)
		}
		badDec := m
		badDec.DecoderLNPrescale = tc.val
		if err := badDec.Validate(); err == nil {
			t.Fatalf("Validate() accepted invalid DecoderLNPrescale (%s=%v)", tc.name, tc.val)
		}
	}

	negEncJSON := m
	negEncJSON.LNPrescale = -0.5
	rawNegEnc, err := json.Marshal(negEncJSON)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ParseWhisperManifest(rawNegEnc, "/tmp/v3t"); err == nil {
		t.Fatal("ParseWhisperManifest accepted negative ln_prescale")
	}

	negDecJSON := m
	negDecJSON.DecoderLNPrescale = -1.0
	rawNegDec, err := json.Marshal(negDecJSON)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ParseWhisperManifest(rawNegDec, "/tmp/v3t"); err == nil {
		t.Fatal("ParseWhisperManifest accepted negative decoder_ln_prescale")
	}
}
