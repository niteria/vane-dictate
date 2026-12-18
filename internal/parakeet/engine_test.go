package parakeet

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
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
	*ane.ExternalMockTransport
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
	tagExecCounts     map[string]int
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
		ExternalMockTransport: ane.NewExternalMockTransport(mt, 0),
		hwxCompute:            compute,
		fdToTag:               map[int]string{},
		hwxToTag:              map[string]string{},
		openFDs:               map[int]bool{},
		loadedFDs:             map[int]bool{},
		activeMmaps:           map[uintptr]int{},
		tagExecCounts:         map[string]int{},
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
	return t.ExternalMockTransport.Close(fd)
}

func (t *trackingMockTransport) Mmap(fd int, offset int64, length int, prot int, flags int) ([]byte, error) {
	buf, err := t.ExternalMockTransport.Mmap(fd, offset, length, prot, flags)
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
	return t.ExternalMockTransport.Munmap(b)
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
	args, err := t.ExternalMockTransport.H16Load(fd, hwx, sections)
	if err != nil {
		return ane.H16LoadArgs{}, err
	}
	t.loadedFDs[fd] = true
	t.fdToTag[fd] = t.hwxToTag[string(hwx)]
	return args, nil
}

func (t *trackingMockTransport) H16LoadExternal(fd int, hwx []byte, sections [4]struct {
	Kind uint32
	Data []byte
}, externalSurfaceFDs []int32) (ane.H16LoadExtArgs, error) {
	t.loadCalls++
	if t.failLoadAt > 0 && t.loadCalls == t.failLoadAt {
		if t.failLoadErr != nil {
			return ane.H16LoadExtArgs{}, t.failLoadErr
		}
		return ane.H16LoadExtArgs{}, syscall.ENOMEM
	}
	if t.maxLoadedPrograms > 0 && len(t.loadedFDs) >= t.maxLoadedPrograms {
		return ane.H16LoadExtArgs{}, syscall.ENOSPC
	}
	args, err := t.ExternalMockTransport.H16LoadExternal(fd, hwx, sections, externalSurfaceFDs)
	if err != nil {
		return ane.H16LoadExtArgs{}, err
	}
	t.loadedFDs[fd] = true
	t.fdToTag[fd] = t.hwxToTag[string(hwx)]
	return args, nil
}

func (t *trackingMockTransport) H16Exec(fd int, bufs [][]byte, surfaceCount int, inPlace bool) error {
	tag, ok := t.fdToTag[fd]
	if !ok {
		return syscall.EINVAL
	}
	t.tagExecCounts[tag]++
	if t.hwxCompute != nil {
		t.MockTransport.ComputeFn = func(inputs [][]byte, _ int) []byte {
			return t.hwxCompute(tag, inputs, 0)
		}
	}
	return t.ExternalMockTransport.H16Exec(fd, bufs, surfaceCount, inPlace)
}

func (t *trackingMockTransport) H16SurfaceCreate(fd int, size uint64, flags uint32) (int32, uint64, error) {
	sfd, actual, err := t.ExternalMockTransport.H16SurfaceCreate(fd, size, flags)
	if err != nil {
		return sfd, actual, err
	}
	t.openCount++
	t.openFDs[int(sfd)] = true
	return sfd, actual, nil
}

func (t *trackingMockTransport) H16ExecSync(fd int, surfaceCount int, inFenceFD int32, outFence bool) (int32, error) {
	tag, ok := t.fdToTag[fd]
	if !ok {
		return -1, syscall.EINVAL
	}
	t.tagExecCounts[tag]++
	if t.hwxCompute != nil {
		t.MockTransport.ComputeFn = func(inputs [][]byte, _ int) []byte {
			return t.hwxCompute(tag, inputs, 0)
		}
	}
	ffd, err := t.ExternalMockTransport.H16ExecSync(fd, surfaceCount, inFenceFD, outFence)
	if err == nil && ffd >= 0 {
		t.openCount++
		t.openFDs[int(ffd)] = true
	}
	return ffd, err
}

func (t *trackingMockTransport) assertClean(tb *testing.T) {
	tb.Helper()
	if len(t.openFDs) != 0 {
		tb.Errorf("leaked open FDs: %v (open=%d close=%d)", t.openFDs, t.openCount, t.closeCount)
	}
	if t.openCount != t.closeCount {
		tb.Errorf("openCount (%d) != closeCount (%d)", t.openCount, t.closeCount)
	}
	if len(t.activeMmaps) != 0 {
		tb.Errorf("leaked active mmaps: %d (mmap=%d munmap=%d)", len(t.activeMmaps), t.mmapCount, t.munmapCount)
	}
	if t.mmapCount != t.munmapCount {
		tb.Errorf("mmapCount (%d) != munmapCount (%d)", t.mmapCount, t.munmapCount)
	}
	if t.closedBeforeUnmap != 0 {
		tb.Errorf("closed %d FDs before unmapping surfaces", t.closedBeforeUnmap)
	}
}

type syntheticParakeetSpec struct {
	dModel      int
	numHeads    int
	headDim     int
	encLayers   int
	predHidden  int
	jointHidden int
	vocab       []string
	durations   []int
	tMel        int
	tEnc        int
	numMelBins  int
	maxSymbols  int
}

func writeSyntheticChain(
	t *testing.T,
	dir string,
	tr *trackingMockTransport,
	tag string,
	logicalInputs []int,
	physicalInputSlots [][]int, // nil => 1:1 logical inputs; else each element lists logical indices packed into that physical input
	logicalOutputs []int,
) string {
	t.Helper()
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", dir, err)
	}

	var surfaces []syntheticSurface
	type stageInSpec map[string]any
	var stageInputs []stageInSpec

	if physicalInputSlots == nil {
		for i, sz := range logicalInputs {
			surfaces = append(surfaces, syntheticSurface{dir: 1, size: uint64(sz)})
			stageInputs = append(stageInputs, stageInSpec{"from": "input", "index": i})
		}
	} else {
		for _, grp := range physicalInputSlots {
			if len(grp) == 1 {
				idx := grp[0]
				surfaces = append(surfaces, syntheticSurface{dir: 1, size: uint64(logicalInputs[idx])})
				stageInputs = append(stageInputs, stageInSpec{"from": "input", "index": idx})
			} else {
				var slots []map[string]any
				off := 0
				for _, idx := range grp {
					sz := logicalInputs[idx]
					slots = append(slots, map[string]any{
						"from":       "input",
						"index":      idx,
						"dst_offset": off,
						"bytes":      sz,
					})
					off += sz
				}
				surfaces = append(surfaces, syntheticSurface{dir: 1, size: uint64(off)})
				stageInputs = append(stageInputs, stageInSpec{"from": "packed", "slots": slots})
			}
		}
	}

	totalOut := 0
	type outMeta struct {
		Name        string `json:"name"`
		N           int    `json:"n"`
		Channels    int    `json:"channels"`
		Height      int    `json:"height"`
		Width       int    `json:"width"`
		RowStride   int    `json:"row_stride"`
		PlaneStride int    `json:"plane_stride"`
		BatchStride int    `json:"batch_stride"`
		Offset      int    `json:"offset"`
		Bytes       int    `json:"bytes"`
	}
	var outMetas []outMeta
	var chainOutputs []map[string]any
	for i, sz := range logicalOutputs {
		outMetas = append(outMetas, outMeta{
			Name:        fmt.Sprintf("out_%d", i),
			N:           1,
			Channels:    sz / RowAlignBytes,
			Height:      1,
			Width:       1,
			RowStride:   RowAlignBytes,
			PlaneStride: RowAlignBytes,
			BatchStride: sz,
			Offset:      totalOut,
			Bytes:       sz,
		})
		chainOutputs = append(chainOutputs, map[string]any{
			"name":   fmt.Sprintf("out_%d", i),
			"stage":  "stage_0",
			"output": i,
		})
		totalOut += sz
	}
	surfaces = append(surfaces, syntheticSurface{dir: 2, size: uint64(totalOut)})

	hwx := buildSyntheticHWX(ane.ChipH17, surfaces, tag)
	tr.hwxToTag[string(hwx)] = tag
	if err := os.WriteFile(filepath.Join(dir, "program.hwx"), hwx, 0o644); err != nil {
		t.Fatalf("write hwx: %v", err)
	}

	stageManifest := map[string]any{
		"op":                      "graph",
		"verification":            "semantic",
		"target":                  "h17",
		"hwx":                     "program.hwx",
		"requires_non_nan_inputs": true,
		"requires_ne_norm_inputs": true,
		"outputs":                 outMetas,
	}
	smRaw, _ := json.MarshalIndent(stageManifest, "", "  ")
	if err := os.WriteFile(filepath.Join(dir, "manifest.json"), smRaw, 0o644); err != nil {
		t.Fatalf("write stage manifest: %v", err)
	}

	var chainIn []map[string]any
	for i, sz := range logicalInputs {
		chainIn = append(chainIn, map[string]any{
			"name":  fmt.Sprintf("in_%d", i),
			"bytes": sz,
		})
	}
	chainDoc := map[string]any{
		"version":                 2,
		"kind":                    "dag",
		"verification":            "semantic",
		"requires_non_nan_inputs": true,
		"requires_ne_norm_inputs": true,
		"inputs":                  chainIn,
		"stages": []map[string]any{
			{
				"name":     "stage_0",
				"hwx":      "program.hwx",
				"manifest": "manifest.json",
				"inputs":   stageInputs,
			},
		},
		"outputs": chainOutputs,
	}
	cmRaw, _ := json.MarshalIndent(chainDoc, "", "  ")
	chainPath := filepath.Join(dir, "chain.json")
	if err := os.WriteFile(chainPath, cmRaw, 0o644); err != nil {
		t.Fatalf("write chain.json: %v", err)
	}
	return chainPath
}

func buildSyntheticParakeetBundle(t *testing.T, tr *trackingMockTransport, spec syntheticParakeetSpec) string {
	t.Helper()
	root := t.TempDir()

	vocabSize := len(spec.vocab)
	blankID := vocabSize
	jointOutDim := vocabSize + 1 + len(spec.durations)

	// embed.bin: [vocabSize+1, predHidden] FP16 where row tok stores fp16(float32(tok+1)) in dim 0
	// and blank row is all zeros.
	embed := make([]byte, (vocabSize+1)*spec.predHidden*2)
	for tok := 0; tok < vocabSize; tok++ {
		u := fp16.FromFloat32(float32(tok + 1))
		binary.LittleEndian.PutUint16(embed[tok*spec.predHidden*2:], u)
	}
	if err := os.WriteFile(filepath.Join(root, "embed.bin"), embed, 0o644); err != nil {
		t.Fatalf("write embed.bin: %v", err)
	}
	vRaw, _ := json.MarshalIndent(spec.vocab, "", "  ")
	if err := os.WriteFile(filepath.Join(root, "vocab.json"), vRaw, 0o644); err != nil {
		t.Fatalf("write vocab.json: %v", err)
	}

	melBytes := SurfSpan(1, spec.tMel, spec.numMelBins)
	encBytes := SurfSpan(spec.dModel, 1, spec.tEnc)
	encProjBytes := SurfSpan(spec.jointHidden, 1, spec.tEnc)
	maskBytes := SurfRow(spec.tEnc)
	stateBytes := SurfSpan(spec.predHidden, 1, 1)
	predBytes := SurfSpan(spec.jointHidden, 1, 1)
	logitsBytes := SurfSpan(jointOutDim, 1, 1)

	writeSyntheticChain(t, filepath.Join(root, "enc_stem"), tr, "stem", []int{melBytes}, nil, []int{encBytes})

	encRefs := make([]EncoderChunkRef, spec.encLayers)
	for i := 0; i < spec.encLayers; i++ {
		rel := fmt.Sprintf("encoder/chunk_%02d", i)
		isLast := i == spec.encLayers-1
		outBytes := encBytes
		outC := spec.dModel
		if isLast {
			outBytes = encProjBytes
			outC = spec.jointHidden
		}
		writeSyntheticChain(
			t,
			filepath.Join(root, rel),
			tr,
			fmt.Sprintf("e%d", i),
			[]int{encBytes, maskBytes, maskBytes},
			[][]int{{0}, {1, 2}},
			[]int{outBytes},
		)
		encRefs[i] = EncoderChunkRef{
			Chain:            rel + "/chain.json",
			LayerStart:       i,
			LayerCount:       1,
			IncludesJointEnc: isLast,
			InputShapes: EncoderChunkInputShapes{
				X:        []int{1, spec.dModel, spec.tEnc},
				EncMask:  []int{1, 1, 1, spec.tEnc},
				ConvMask: []int{1, 1, spec.tEnc},
			},
			OutputShape: []int{1, outC, spec.tEnc},
		}
	}

	writeSyntheticChain(
		t,
		filepath.Join(root, "pred_step"),
		tr,
		"pred",
		[]int{stateBytes, stateBytes, stateBytes, stateBytes, stateBytes},
		[][]int{{0}, {1}, {2, 3, 4}},
		[]int{predBytes, stateBytes, stateBytes, stateBytes, stateBytes},
	)
	writeSyntheticChain(
		t,
		filepath.Join(root, "joint_step"),
		tr,
		"jnt",
		[]int{predBytes, predBytes},
		nil,
		[]int{logitsBytes},
	)

	melCfg := DefaultMelConfig()
	melCfg.NumMelBins = spec.numMelBins

	manifest := ParakeetManifest{
		Version:                 1,
		ModelType:               "parakeet_tdt",
		ModelName:               "synthetic/parakeet-tdt",
		SourceFormat:            "hf_safetensors",
		Target:                  "h17",
		DType:                   "fp16",
		DModel:                  spec.dModel,
		IntermediateSize:        spec.dModel * 4,
		NumHeads:                spec.numHeads,
		HeadDim:                 spec.headDim,
		EncoderLayers:           spec.encLayers,
		ConvKernelSize:          9,
		SubsamplingFactor:       8,
		SubsamplingConvChannels: 16,
		PredHidden:              spec.predHidden,
		PredLayers:              2,
		JointHidden:             spec.jointHidden,
		VocabSize:               vocabSize,
		BlankID:                 int32(blankID),
		Durations:               spec.durations,
		JointOutDim:             jointOutDim,
		MaxSymbols:              spec.maxSymbols,
		TMel:                    spec.tMel,
		TEnc:                    spec.tEnc,
		Mel:                     melCfg,
		LNEps:                   1e-5,
		BNEps:                   1e-5,
		LNPrescale:              1.0 / 256.0,
		MaskValue:               -1000.0,
		EmbedPath:               "embed.bin",
		EmbedShape:              []int{vocabSize + 1, spec.predHidden},
		VocabPath:               "vocab.json",
		TokenizerPath:           nil,
		EncStem: EncStemRef{
			Chain:       "enc_stem/chain.json",
			InputShape:  []int{1, 1, spec.tMel, spec.numMelBins},
			OutputShape: []int{1, spec.dModel, spec.tEnc},
		},
		EncoderChunks: encRefs,
		PredStep: PredStepRef{
			Chain:       "pred_step/chain.json",
			InputNames:  []string{"x_t", "h0", "c0", "h1", "c1"},
			OutputNames: []string{"pred_u", "h0_out", "c0_out", "h1_out", "c1_out"},
			StateShape:  []int{1, spec.predHidden, 1, 1},
			PredShape:   []int{1, spec.jointHidden, 1, 1},
		},
		JointStep: JointStepRef{
			Chain:       "joint_step/chain.json",
			InputNames:  []string{"enc_t", "pred_u"},
			InputShape:  []int{1, spec.jointHidden, 1, 1},
			OutputShape: []int{1, jointOutDim, 1, 1},
		},
	}
	mRaw, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		t.Fatalf("marshal manifest: %v", err)
	}
	if err := os.WriteFile(filepath.Join(root, "manifest.json"), mRaw, 0o644); err != nil {
		t.Fatalf("write manifest.json: %v", err)
	}
	return root
}

func defaultSyntheticSpec() syntheticParakeetSpec {
	return syntheticParakeetSpec{
		dModel:      8,
		numHeads:    2,
		headDim:     4,
		encLayers:   3,
		predHidden:  4,
		jointHidden: 4,
		vocab:       []string{"▁Hello", ",", "▁world", "!", "▁bon", "jour"},
		durations:   []int{0, 1, 2, 3, 4},
		tMel:        64,
		tEnc:        8,
		numMelBins:  16,
		maxSymbols:  2,
	}
}

func TestManifestStrictValidation(t *testing.T) {
	tr := newTrackingMockTransport(ane.ChipH17, nil)
	spec := defaultSyntheticSpec()
	dir := buildSyntheticParakeetBundle(t, tr, spec)

	raw, err := os.ReadFile(filepath.Join(dir, "manifest.json"))
	if err != nil {
		t.Fatalf("read manifest: %v", err)
	}
	m, err := ParseParakeetManifest(raw, dir)
	if err != nil {
		t.Fatalf("valid manifest rejected: %v", err)
	}
	if m.BlankID != int32(len(spec.vocab)) || m.JointOutDim != len(spec.vocab)+1+len(spec.durations) {
		t.Fatalf("unexpected parsed fields: %+v", m)
	}

	// Reject unknown fields.
	var obj map[string]any
	if err := json.Unmarshal(raw, &obj); err != nil {
		t.Fatal(err)
	}
	obj["unexpected_extra_field"] = 123
	badUnknown, _ := json.Marshal(obj)
	if _, err := ParseParakeetManifest(badUnknown, dir); err == nil {
		t.Fatal("expected unknown field to be rejected")
	}

	// Reject trailing JSON.
	if _, err := ParseParakeetManifest(append(append([]byte{}, raw...), []byte(" {}")...), dir); err == nil {
		t.Fatal("expected trailing JSON to be rejected")
	}

	// Reject invalid prescale / mask_value / epsilons / durations.
	mutateAndExpectErr := func(name string, fn func(*ParakeetManifest)) {
		t.Helper()
		cp, err := ParseParakeetManifest(raw, dir)
		if err != nil {
			t.Fatalf("%s setup: %v", name, err)
		}
		fn(cp)
		if err := cp.Validate(); err == nil {
			t.Errorf("%s: expected Validate error, got nil", name)
		}
	}

	mutateAndExpectErr("negative ln_prescale", func(m *ParakeetManifest) { m.LNPrescale = -0.25 })
	mutateAndExpectErr("zero ln_prescale", func(m *ParakeetManifest) { m.LNPrescale = 0 })
	mutateAndExpectErr("NaN ln_prescale", func(m *ParakeetManifest) { m.LNPrescale = float32(math.NaN()) })
	mutateAndExpectErr("Inf ln_prescale", func(m *ParakeetManifest) { m.LNPrescale = float32(math.Inf(1)) })
	mutateAndExpectErr("positive mask_value", func(m *ParakeetManifest) { m.MaskValue = 1.0 })
	mutateAndExpectErr("zero mask_value", func(m *ParakeetManifest) { m.MaskValue = 0.0 })
	mutateAndExpectErr("NaN mask_value", func(m *ParakeetManifest) { m.MaskValue = float32(math.NaN()) })
	mutateAndExpectErr("Inf mask_value", func(m *ParakeetManifest) { m.MaskValue = float32(math.Inf(-1)) })
	mutateAndExpectErr("FP16 overflow mask_value", func(m *ParakeetManifest) { m.MaskValue = -100000.0 })
	mutateAndExpectErr("negative ln_eps", func(m *ParakeetManifest) { m.LNEps = -1e-5 })
	mutateAndExpectErr("NaN bn_eps", func(m *ParakeetManifest) { m.BNEps = math.NaN() })
	mutateAndExpectErr("wrong blank_id", func(m *ParakeetManifest) { m.BlankID = 0 })
	mutateAndExpectErr("negative duration", func(m *ParakeetManifest) { m.Durations = []int{0, -1} })
	mutateAndExpectErr("non-contiguous encoder_chunks", func(m *ParakeetManifest) { m.EncoderChunks[1].LayerStart = 99 })
	mutateAndExpectErr("missing final includes_joint_enc", func(m *ParakeetManifest) { m.EncoderChunks[len(m.EncoderChunks)-1].IncludesJointEnc = false })
}

func TestSurfaceHelpersAndDetokenizerAndArgmax(t *testing.T) {
	// -0.0 canonicalization in PackMelSurface, FillEncMasks, PackPredEmbedding, ExtractEncFrame.
	negZero := float32(math.Copysign(0, -1))
	melSurf := make([]byte, SurfSpan(1, 2, 4))
	if err := PackMelSurface(melSurf, []float32{negZero, 1.0, -2.0, 0.5, 0.0, negZero, 3.0, -0.25}, 2, 4); err != nil {
		t.Fatalf("PackMelSurface: %v", err)
	}
	if binary.LittleEndian.Uint16(melSurf[0:]) != fp16.PosZero {
		t.Fatalf("expected -0.0 canonicalized to +0.0")
	}

	encMask := make([]byte, SurfRow(4))
	convMask := make([]byte, SurfRow(4))
	if err := FillEncMasks(encMask, convMask, 2, 4, fp16.FromFloat32(-1000.0)); err != nil {
		t.Fatalf("FillEncMasks: %v", err)
	}
	if binary.LittleEndian.Uint16(encMask[0:]) != 0 || binary.LittleEndian.Uint16(encMask[4:]) != fp16.FromFloat32(-1000.0) {
		t.Fatalf("unexpected encMask contents")
	}
	if binary.LittleEndian.Uint16(convMask[0:]) != fp16.FromFloat32(1.0) || binary.LittleEndian.Uint16(convMask[4:]) != 0 {
		t.Fatalf("unexpected convMask contents")
	}

	// GreedyArgmax handles NaN and -Inf safely.
	idx, err := GreedyArgmax([]float32{float32(math.NaN()), float32(math.Inf(-1)), -3.5, -1.25, float32(math.NaN())})
	if err != nil || idx != 3 {
		t.Fatalf("GreedyArgmax = (%d, %v), want (3, nil)", idx, err)
	}
	if _, err := GreedyArgmax([]float32{float32(math.NaN()), float32(math.Inf(-1))}); err == nil {
		t.Fatal("expected error when all logits are NaN/-Inf")
	}

	// SentencePiece BPE detokenizer.
	vocab := []string{"▁Hello", ",", "▁world", "!"}
	if got := DetokenizeSentencePiece(vocab, []int32{0, 1, 4, 2, 3}, 4); got != "Hello, world!" {
		t.Fatalf("DetokenizeSentencePiece = %q, want %q", got, "Hello, world!")
	}

	// Fallback tokenizer.json loader (map form and list form).
	tmp := t.TempDir()
	tokPath := "tokenizer.json"
	m := &ParakeetManifest{
		VocabSize:     3,
		TokenizerPath: &tokPath,
		BaseDir:       tmp,
	}
	if err := os.WriteFile(filepath.Join(tmp, tokPath), []byte(`{"model":{"vocab":{"▁a":0,"b":1,"▁c":2}}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	vMap, err := loadParakeetVocab(m)
	if err != nil || !reflect.DeepEqual(vMap, []string{"▁a", "b", "▁c"}) {
		t.Fatalf("tokenizer.json map vocab = (%v, %v)", vMap, err)
	}
	if err := os.WriteFile(filepath.Join(tmp, tokPath), []byte(`{"model":{"vocab":[["▁x", -1.0], ["y", -2.0], ["▁z", -3.0]]}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	vList, err := loadParakeetVocab(m)
	if err != nil || !reflect.DeepEqual(vList, []string{"▁x", "y", "▁z"}) {
		t.Fatalf("tokenizer.json list vocab = (%v, %v)", vList, err)
	}
}

// buildTDTScenarioCompute constructs a stateful mock ANE compute handler exercising ALL TDT
// greedy transitions across validEncLen=6 frames:
//   - t=0: blank (id=6) with dur=0 -> forced advance to t=1 (LSTM state stays at initial 1)
//   - t=1: token 0 ("▁Hello") with dur=0 (sym 1/2), then token 1 (",") with dur=0 (sym 2/2 -> max_symbols forces t=2!)
//   - t=2: blank (id=6) with dur=2 -> skips directly to t=4 (t=3 never visited!)
//   - t=4: token 2 ("▁world") with dur=1 -> advances to t=5
//   - t=5: token 3 ("!") with dur=1 -> advances to t=6 (loop ends!)
//
// Expected transcript: "Hello, world!", tokens [0, 1, 2, 3], predSteps=5 (1 init + 4 emissions), jointSteps=6.
func buildTDTScenarioCompute(spec syntheticParakeetSpec) func(tag string, inputs [][]byte, outSize int) []byte {
	encBytes := SurfSpan(spec.dModel, 1, spec.tEnc)
	encProjBytes := SurfSpan(spec.jointHidden, 1, spec.tEnc)
	stateBytes := SurfSpan(spec.predHidden, 1, 1)
	predBytes := SurfSpan(spec.jointHidden, 1, 1)
	jointOutDim := len(spec.vocab) + 1 + len(spec.durations)
	logitsBytes := SurfSpan(jointOutDim, 1, 1)
	rowStride := SurfRow(spec.tEnc)
	blankID := len(spec.vocab)

	return func(tag string, inputs [][]byte, _ int) []byte {
		switch tag {
		case "stem":
			return make([]byte, encBytes)
		case "e0", "e1":
			return make([]byte, encBytes)
		case "e2":
			// Encode frame index t into channel 0 of encProj[0, t] so joint_step knows exact t.
			out := make([]byte, encProjBytes)
			for t := 0; t < spec.tEnc; t++ {
				binary.LittleEndian.PutUint16(out[0*rowStride+2*t:], fp16.FromFloat32(float32(t)))
			}
			return out
		case "pred":
			// inputs[0] = x_t, inputs[1] = h0, inputs[2] = packed(c0, h1, c1).
			// Increment h0[0] by 1 on every pred_step call and expose step counter in pred_u[0].
			h0Val := fp16.ToFloat32(binary.LittleEndian.Uint16(inputs[1][0:]))
			nextStep := h0Val + 1.0
			out := make([]byte, predBytes+4*stateBytes)
			u := fp16.FromFloat32(nextStep)
			binary.LittleEndian.PutUint16(out[0:], u)         // pred_u[0] = step count (1 after init, 2 after 1st emit, ...)
			binary.LittleEndian.PutUint16(out[predBytes:], u) // h0_out[0] = nextStep
			binary.LittleEndian.PutUint16(out[predBytes+stateBytes:], u)
			return out
		case "jnt":
			tIdx := int(math.Round(float64(fp16.ToFloat32(binary.LittleEndian.Uint16(inputs[0][0:])))))
			predStep := int(math.Round(float64(fp16.ToFloat32(binary.LittleEndian.Uint16(inputs[1][0:])))))

			tokChoice := blankID
			durIdx := 1 // dur=1 default
			switch {
			case tIdx == 0 && predStep == 1:
				tokChoice, durIdx = blankID, 0 // blank + dur=0 -> forced advance to t=1
			case tIdx == 1 && predStep == 1:
				tokChoice, durIdx = 0, 0 // "▁Hello" + dur=0 (sym 1/2)
			case tIdx == 1 && predStep == 2:
				tokChoice, durIdx = 1, 0 // "," + dur=0 (sym 2/2 -> max_symbols=2 forces t=2!)
			case tIdx == 2 && predStep == 3:
				tokChoice, durIdx = blankID, 2 // blank + dur=2 -> jumps to t=4 (skips t=3!)
			case tIdx == 4 && predStep == 3:
				tokChoice, durIdx = 2, 1 // "▁world" + dur=1 -> t=5
			case tIdx == 5 && predStep == 4:
				tokChoice, durIdx = 3, 1 // "!" + dur=1 -> t=6 (done)
			default:
				// Unexpected frame/state combination -> emit token 5 ("jour") so test fails visibly.
				tokChoice, durIdx = 5, 1
			}

			out := make([]byte, logitsBytes)
			for i := 0; i < jointOutDim; i++ {
				binary.LittleEndian.PutUint16(out[i*RowAlignBytes:], fp16.FromFloat32(-5.0))
			}
			binary.LittleEndian.PutUint16(out[tokChoice*RowAlignBytes:], fp16.FromFloat32(10.0))
			binary.LittleEndian.PutUint16(out[(len(spec.vocab)+1+durIdx)*RowAlignBytes:], fp16.FromFloat32(10.0))
			return out
		default:
			panic("unexpected chain tag: " + tag)
		}
	}
}

func testAudioFor6EncFrames() []float32 {
	// validMelLen = 48 -> SubsampledEncLen(48, 8) = 6 frames.
	n := 48 * ParakeetHopLength
	samples := make([]float32, n)
	for i := range samples {
		samples[i] = float32(0.25 * math.Sin(float64(i)*0.05))
	}
	return samples
}

func TestParakeetEngineModesAndTDTLoopAndLeakFreedom(t *testing.T) {
	spec := defaultSyntheticSpec()
	modes := []struct {
		name         string
		maxLoaded    int
		wantMode     string
		wantZeroSwap bool
	}{
		// 1 stem + 3 enc chunks + 2 decode chains = 6 chains total.
		{name: "resident", maxLoaded: 0, wantMode: "resident", wantZeroSwap: true},
		// Encode (4 chains) fits, encode+decode (6) hits ENOSPC -> phase-swapped.
		{name: "phase-swapped", maxLoaded: 4, wantMode: "phase-swapped", wantZeroSwap: false},
		// Even encode (4 chains) hits ENOSPC -> natural stream-encode + 2-stage resident decode.
		{name: "stream-encode", maxLoaded: 2, wantMode: "stream-encode", wantZeroSwap: false},
	}

	for _, tc := range modes {
		t.Run(tc.name, func(t *testing.T) {
			tr := newTrackingMockTransport(ane.ChipH17, buildTDTScenarioCompute(spec))
			tr.maxLoadedPrograms = tc.maxLoaded
			bundleDir := buildSyntheticParakeetBundle(t, tr, spec)

			eng, err := OpenParakeetEngine(tr, bundleDir, EngineOptions{InPlace: true})
			if err != nil {
				t.Fatalf("OpenParakeetEngine: %v", err)
			}
			if eng.ResidencyMode() != tc.wantMode {
				t.Fatalf("ResidencyMode() = %q, want %q", eng.ResidencyMode(), tc.wantMode)
			}
			if !reflect.DeepEqual(eng.Vocab(), spec.vocab) {
				t.Fatalf("Vocab() = %v, want %v", eng.Vocab(), spec.vocab)
			}

			samples := testAudioFor6EncFrames()
			for run := 0; run < 2; run++ {
				var streamed strings.Builder
				res, err := eng.TranscribeSamples(samples, TranscribeConfig{}, func(_ int32, chunk string) {
					streamed.WriteString(chunk)
				})
				if err != nil {
					t.Fatalf("run %d TranscribeSamples: %v", run, err)
				}
				if res.Text != "Hello, world!" {
					t.Fatalf("run %d text=%q != %q (tokens=%v)", run, res.Text, "Hello, world!", res.GeneratedTokens)
				}
				if streamed.String() != res.Text {
					t.Fatalf("run %d streamed=%q != text=%q", run, streamed.String(), res.Text)
				}
				wantToks := []int32{0, 1, 2, 3}
				if !reflect.DeepEqual(res.GeneratedTokens, wantToks) {
					t.Fatalf("run %d tokens=%v != %v", run, res.GeneratedTokens, wantToks)
				}
				if res.PredSteps != 5 || res.JointSteps != 6 {
					t.Fatalf("run %d predSteps=%d jointSteps=%d, want 5, 6", run, res.PredSteps, res.JointSteps)
				}
				if tc.wantZeroSwap && res.PhaseSwapMS != 0 {
					t.Fatalf("run %d resident mode expected PhaseSwapMS=0, got %v", run, res.PhaseSwapMS)
				}
			}

			// Verify empty & sub-frame audio cleanly produce empty transcript.
			emptyRes, err := eng.TranscribeSamples(nil, TranscribeConfig{}, nil)
			if err != nil || emptyRes.Text != "" || emptyRes.GeneratedCount != 0 || emptyRes.ValidEncLen != 0 {
				t.Fatalf("empty audio result unexpected: %+v err=%v", emptyRes, err)
			}
			shortRes, err := eng.TranscribeSamples(make([]float32, 80), TranscribeConfig{}, nil)
			if err != nil || shortRes.Text != "" || shortRes.GeneratedCount != 0 || shortRes.ValidEncLen != 0 {
				t.Fatalf("short audio result unexpected: %+v err=%v", shortRes, err)
			}

			// Idempotent Close + strict FD/mmap leak verification.
			if err := eng.Close(); err != nil {
				t.Fatalf("Close: %v", err)
			}
			if err := eng.Close(); err != nil {
				t.Fatalf("second Close: %v", err)
			}
			tr.assertClean(t)
		})
	}
}

func TestOpenParakeetEngineAtomicRollbackOnMidLoadFailure(t *testing.T) {
	spec := defaultSyntheticSpec()
	tr := newTrackingMockTransport(ane.ChipH17, buildTDTScenarioCompute(spec))
	bundleDir := buildSyntheticParakeetBundle(t, tr, spec)

	// Inject non-ENOSPC failure on the 3rd H16Load call (mid-encoder load).
	tr.failLoadAt = 3
	tr.failLoadErr = syscall.ENOMEM
	if _, err := OpenParakeetEngine(tr, bundleDir, EngineOptions{InPlace: true}); err == nil {
		t.Fatal("expected OpenParakeetEngine to fail on injected ENOMEM")
	}
	tr.assertClean(t)

	// Inject non-ENOSPC failure on the 6th H16Load call (joint_step after pred_step loaded).
	tr2 := newTrackingMockTransport(ane.ChipH17, buildTDTScenarioCompute(spec))
	bundleDir2 := buildSyntheticParakeetBundle(t, tr2, spec)
	tr2.failLoadAt = 6
	tr2.failLoadErr = syscall.EIO
	if _, err := OpenParakeetEngine(tr2, bundleDir2, EngineOptions{InPlace: true}); err == nil {
		t.Fatal("expected OpenParakeetEngine to fail on injected EIO during joint_step load")
	}
	tr2.assertClean(t)
}

func TestParakeetEngineVocab(t *testing.T) {
	var nilEng *ParakeetEngine
	if got := nilEng.Vocab(); got != nil {
		t.Fatalf("nil (*ParakeetEngine).Vocab() = %v, want nil", got)
	}

	spec := defaultSyntheticSpec()
	tr := newTrackingMockTransport(ane.ChipH17, buildTDTScenarioCompute(spec))
	bundleDir := buildSyntheticParakeetBundle(t, tr, spec)

	eng, err := OpenParakeetEngine(tr, bundleDir, EngineOptions{InPlace: true})
	if err != nil {
		t.Fatalf("OpenParakeetEngine: %v", err)
	}
	if !reflect.DeepEqual(eng.Vocab(), spec.vocab) {
		t.Fatalf("eng.Vocab() = %v, want %v", eng.Vocab(), spec.vocab)
	}
	if err := eng.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	tr.assertClean(t)
}

func setNeNormFalse(t *testing.T, dir string) {
	t.Helper()
	for _, fn := range []string{"chain.json", "manifest.json"} {
		p := filepath.Join(dir, fn)
		raw, err := os.ReadFile(p)
		if err != nil {
			t.Fatalf("read %s: %v", p, err)
		}
		updated := strings.ReplaceAll(string(raw), `"requires_ne_norm_inputs": true`, `"requires_ne_norm_inputs": false`)
		if err := os.WriteFile(p, []byte(updated), 0o644); err != nil {
			t.Fatalf("write %s: %v", p, err)
		}
	}
}

func TestParakeetEngineExternalSurfacesAndSyncExec(t *testing.T) {
	spec := defaultSyntheticSpec()
	tr := newTrackingMockTransport(ane.ChipH17, buildTDTScenarioCompute(spec))
	tr.ExternalMockTransport.CapFlags = ane.CapH16ExternalSurfaces
	bundleDir := buildSyntheticParakeetBundle(t, tr, spec)
	// Match real compiled Parakeet bundles where encoder chunks and joint_step do not
	// require NE -0.0 normalization while pred_step (LSTM LUTs) does.
	for i := 0; i < spec.encLayers; i++ {
		setNeNormFalse(t, filepath.Join(bundleDir, "encoder", fmt.Sprintf("chunk_%02d", i)))
	}
	setNeNormFalse(t, filepath.Join(bundleDir, "joint_step"))

	eng, err := OpenParakeetEngine(tr, bundleDir, EngineOptions{InPlace: true})
	if err != nil {
		t.Fatalf("OpenParakeetEngine: %v", err)
	}
	if !eng.extEncodeActive {
		t.Fatal("expected extEncodeActive=true when CapH16ExternalSurfaces is advertised")
	}
	if !eng.extDecodeActive {
		t.Fatal("expected extDecodeActive=true when CapH16ExternalSurfaces is advertised")
	}
	if !eng.jointDirectExec {
		t.Fatal("expected jointDirectExec=true")
	}
	if tr.ExternalMockTransport.SurfaceCreateCalls < 5 {
		t.Fatalf("expected >=5 external surfaces created (encode+decode), got %d", tr.ExternalMockTransport.SurfaceCreateCalls)
	}

	samples := testAudioFor6EncFrames()
	for run := 0; run < 2; run++ {
		res, err := eng.TranscribeSamples(samples, TranscribeConfig{}, nil)
		if err != nil {
			t.Fatalf("run %d TranscribeSamples: %v", run, err)
		}
		if res.Text != "Hello, world!" {
			t.Fatalf("run %d text=%q != %q (tokens=%v)", run, res.Text, "Hello, world!", res.GeneratedTokens)
		}
		if res.ResidencyMode != "resident" || res.PhaseSwapMS != 0 {
			t.Fatalf("run %d unexpected residency=%q swap=%v", run, res.ResidencyMode, res.PhaseSwapMS)
		}
	}
	if tr.ExternalMockTransport.ExecSyncCalls != 2*(1+spec.encLayers) {
		t.Fatalf("ExecSyncCalls = %d, want %d", tr.ExternalMockTransport.ExecSyncCalls, 2*(1+spec.encLayers))
	}
	if tr.ExternalMockTransport.OpenFencesCount() != 0 {
		t.Fatalf("leaked fences: %d", tr.ExternalMockTransport.OpenFencesCount())
	}

	if err := eng.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if tr.ExternalMockTransport.OpenExtSurfacesCount() != 0 {
		t.Fatalf("leaked external surfaces: %d", tr.ExternalMockTransport.OpenExtSurfacesCount())
	}
	tr.assertClean(t)

	// Verify ENOSPC during external-surface load rolls back external surfaces cleanly
	// and falls back to stream-encode without leaks.
	tr2 := newTrackingMockTransport(ane.ChipH17, buildTDTScenarioCompute(spec))
	tr2.ExternalMockTransport.CapFlags = ane.CapH16ExternalSurfaces
	tr2.maxLoadedPrograms = 2
	bundleDir2 := buildSyntheticParakeetBundle(t, tr2, spec)
	for i := 0; i < spec.encLayers; i++ {
		setNeNormFalse(t, filepath.Join(bundleDir2, "encoder", fmt.Sprintf("chunk_%02d", i)))
	}
	setNeNormFalse(t, filepath.Join(bundleDir2, "joint_step"))

	eng2, err := OpenParakeetEngine(tr2, bundleDir2, EngineOptions{InPlace: true})
	if err != nil {
		t.Fatalf("OpenParakeetEngine ENOSPC fallback: %v", err)
	}
	if eng2.ResidencyMode() != "stream-encode" || eng2.extEncodeActive {
		t.Fatalf("expected stream-encode fallback, got residency=%q extEncode=%v", eng2.ResidencyMode(), eng2.extEncodeActive)
	}
	if tr2.ExternalMockTransport.OpenExtSurfacesCount() != 0 {
		t.Fatalf("leaked external surfaces after ENOSPC rollback: %d", tr2.ExternalMockTransport.OpenExtSurfacesCount())
	}
	res2, err := eng2.TranscribeSamples(samples, TranscribeConfig{}, nil)
	if err != nil || res2.Text != "Hello, world!" {
		t.Fatalf("stream-encode fallback transcribe: text=%q err=%v", res2.Text, err)
	}
	if err := eng2.Close(); err != nil {
		t.Fatalf("Close eng2: %v", err)
	}
	tr2.assertClean(t)
}
