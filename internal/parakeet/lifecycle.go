package parakeet

import (
	"fmt"
	"time"

	"github.com/aurora-silicon/vane/pkg/ane"
)

func prepareAndCheckChain(
	tr ane.Transport,
	path string,
	opts ane.ChainPrepareOptions,
	label string,
	wantInputs []int,
	wantOutputs []int,
) (*ane.PreparedChain, error) {
	cm, err := ane.LoadChainManifest(path)
	if err != nil {
		return nil, fmt.Errorf("%s load chain manifest %q: %w", label, path, err)
	}
	pc, err := ane.PrepareChain(tr, cm, opts)
	if err != nil {
		return nil, fmt.Errorf("%s prepare chain %q: %w", label, path, err)
	}
	if err := validateChainGeometry(pc, label, wantInputs, wantOutputs); err != nil {
		_ = pc.Close()
		return nil, err
	}
	return pc, nil
}

func validateChainGeometry(pc *ane.PreparedChain, label string, wantInputs, wantOutputs []int) error {
	if pc.InputCount() != len(wantInputs) {
		return fmt.Errorf("%s input count %d != expected %d", label, pc.InputCount(), len(wantInputs))
	}
	for i, want := range wantInputs {
		got, ok := pc.InputSize(i)
		if !ok || got != want {
			return fmt.Errorf("%s input[%d] size %d != expected %d", label, i, got, want)
		}
	}
	if pc.OutputCount() != len(wantOutputs) {
		return fmt.Errorf("%s output count %d != expected %d", label, pc.OutputCount(), len(wantOutputs))
	}
	for i, want := range wantOutputs {
		got, ok := pc.OutputSize(i)
		if !ok || got != want {
			return fmt.Errorf("%s output[%d] size %d != expected %d", label, i, got, want)
		}
	}
	return nil
}

func bindOrAllocInputSurface(pc *ane.PreparedChain, idx, wantBytes int) []byte {
	if sl, ok := pc.InputSlice(idx); ok && len(sl) == wantBytes {
		clear(sl)
		return sl
	}
	return make([]byte, wantBytes)
}

func closeChain(pc **ane.PreparedChain, firstErr *error) {
	if *pc == nil {
		return
	}
	if err := (*pc).Close(); err != nil && *firstErr == nil {
		*firstErr = err
	}
	*pc = nil
}

func closeExtSurf(s **ane.ExternalSurface, firstErr *error) {
	if *s == nil {
		return
	}
	if err := (*s).Close(); err != nil && *firstErr == nil {
		*firstErr = err
	}
	*s = nil
}

func prepareManifestAndCheckChain(
	tr ane.Transport,
	cm *ane.ChainManifest,
	opts ane.ChainPrepareOptions,
	ext *ane.ExternalSurfaceBindings,
	label string,
	wantInputs []int,
	wantOutputs []int,
) (*ane.PreparedChain, error) {
	pc, err := ane.PrepareChainExternal(tr, cm, opts, ext)
	if err != nil {
		return nil, fmt.Errorf("%s prepare chain: %w", label, err)
	}
	if err := validateChainGeometry(pc, label, wantInputs, wantOutputs); err != nil {
		_ = pc.Close()
		return nil, err
	}
	return pc, nil
}

type extEncodeLayout struct {
	packed        bool
	packedSize    int
	encMaskOff    int
	convMaskOff   int
	maskInputSlot int // packed mask slot index (1) when packed
	encMaskSlot   int // direct enc_mask slot index (1) when !packed
	convMaskSlot  int // direct conv_mask slot index (2) when !packed
}

func inspectExtEncodeLayout(stemCM *ane.ChainManifest, chunkCMs []*ane.ChainManifest, encMaskBytes, convMaskBytes int) (extEncodeLayout, bool) {
	if stemCM == nil || len(stemCM.Stages) != 1 || len(stemCM.Outputs) != 1 || len(chunkCMs) == 0 {
		return extEncodeLayout{}, false
	}
	var layout extEncodeLayout
	for i, cm := range chunkCMs {
		if cm == nil || len(cm.Stages) != 1 || len(cm.Outputs) != 1 || cm.RequiresNeNormInputs {
			return extEncodeLayout{}, false
		}
		ins := cm.Stages[0].Inputs
		if len(ins) < 2 || ins[0].From != "input" || ins[0].Index != 0 {
			return extEncodeLayout{}, false
		}
		var cur extEncodeLayout
		if ins[1].From == "packed" && len(ins[1].Slots) == 2 {
			cur.packed = true
			cur.maskInputSlot = 1
			foundEnc, foundConv := false, false
			maxEnd := 0
			for _, sl := range ins[1].Slots {
				if sl.From != "input" {
					return extEncodeLayout{}, false
				}
				switch sl.Index {
				case 1:
					if sl.Bytes != encMaskBytes {
						return extEncodeLayout{}, false
					}
					cur.encMaskOff = sl.DstOffset
					foundEnc = true
				case 2:
					if sl.Bytes != convMaskBytes {
						return extEncodeLayout{}, false
					}
					cur.convMaskOff = sl.DstOffset
					foundConv = true
				default:
					return extEncodeLayout{}, false
				}
				if end := sl.DstOffset + sl.Bytes; end > maxEnd {
					maxEnd = end
				}
			}
			if !foundEnc || !foundConv || maxEnd <= 0 {
				return extEncodeLayout{}, false
			}
			cur.packedSize = maxEnd
		} else if len(ins) >= 3 && ins[1].From == "input" && ins[1].Index == 1 && ins[2].From == "input" && ins[2].Index == 2 {
			cur.packed = false
			cur.encMaskSlot = 1
			cur.convMaskSlot = 2
		} else {
			return extEncodeLayout{}, false
		}
		if i == 0 {
			layout = cur
		} else if cur != layout {
			return extEncodeLayout{}, false
		}
	}
	return layout, true
}

func (e *ParakeetEngine) encoderChunkOutputBytes(ref EncoderChunkRef) int {
	if ref.IncludesJointEnc {
		return e.encProjBytes
	}
	return e.encBytes
}

// loadEncodeChains prepares enc_stem and all encoder_chunks atomically (LIFO rollback on error).
// When InPlace is enabled and the driver advertises DRM_ANE_CAP_H16_EXTERNAL_SURFACES,
// intermediate ping-pong activations, masks, and the final projection are bound to shared
// session-scoped ANE dma-buf surfaces for zero-copy in-kernel fenced execution.
func (e *ParakeetEngine) loadEncodeChains() error {
	loaded := false
	defer func() {
		if !loaded {
			_ = e.unloadEncodeChains()
		}
	}()

	m := e.manifest
	stemCM, err := ane.LoadChainManifest(m.ResolvePath(m.EncStem.Chain))
	if err != nil {
		return fmt.Errorf("enc_stem load chain manifest: %w", err)
	}
	chunkCMs := make([]*ane.ChainManifest, len(m.EncoderChunks))
	for ci, ref := range m.EncoderChunks {
		cm, err := ane.LoadChainManifest(m.ResolvePath(ref.Chain))
		if err != nil {
			return fmt.Errorf("encoder_chunks[%d] load chain manifest: %w", ci, err)
		}
		chunkCMs[ci] = cm
	}

	if e.prepOpts.InPlace {
		if layout, ok := inspectExtEncodeLayout(stemCM, chunkCMs, e.encMaskBytes, e.convMaskBytes); ok {
			if supported, devPath, probeErr := ane.ProbeExternalSurfaces(e.tr, e.prepOpts.Device, 0); probeErr == nil && supported {
				if err := e.loadEncodeChainsExternal(devPath, stemCM, chunkCMs, layout); err == nil {
					e.encodeLoaded = true
					loaded = true
					return nil
				} else if err != nil {
					// Clean up partial external resources; propagate ENOSPC directly so
					// OpenParakeetEngine enters streaming mode cleanly.
					_ = e.unloadEncodeChains()
					return err
				}
			}
		}
	}

	stemPC, err := prepareManifestAndCheckChain(
		e.tr,
		stemCM,
		e.prepOpts,
		nil,
		"enc_stem",
		[]int{e.melBytes},
		[]int{e.encBytes},
	)
	if err != nil {
		return err
	}
	e.encStem = stemPC
	e.melSurf = bindOrAllocInputSurface(stemPC, 0, e.melBytes)
	e.encStemIn = [][]byte{e.melSurf}
	e.encStemOut = [][]byte{e.encBufA}

	e.encoderChunks = make([]encoderChunkRuntime, 0, len(m.EncoderChunks))
	for ci, ref := range m.EncoderChunks {
		label := fmt.Sprintf("encoder_chunks[%d]", ci)
		outBytes := e.encoderChunkOutputBytes(ref)
		pc, err := prepareManifestAndCheckChain(
			e.tr,
			chunkCMs[ci],
			e.prepOpts,
			nil,
			label,
			[]int{e.encBytes, e.encMaskBytes, e.convMaskBytes},
			[]int{outBytes},
		)
		if err != nil {
			return err
		}
		e.encoderChunks = append(e.encoderChunks, encoderChunkRuntime{
			ref:     ref,
			chain:   pc,
			inputs:  make([][]byte, 3),
			outputs: make([][]byte, 1),
		})
	}

	e.encodeLoaded = true
	loaded = true
	return nil
}

func (e *ParakeetEngine) loadEncodeChainsExternal(
	devPath string,
	stemCM *ane.ChainManifest,
	chunkCMs []*ane.ChainManifest,
	layout extEncodeLayout,
) error {
	var err error
	e.extEncPing, err = ane.AllocateExternalSurface(e.tr, devPath, 0, e.encBytes, true, false)
	if err != nil {
		return err
	}
	if len(chunkCMs) >= 2 {
		e.extEncPong, err = ane.AllocateExternalSurface(e.tr, devPath, 0, e.encBytes, true, false)
		if err != nil {
			return err
		}
	}
	if layout.packed {
		e.extEncMasks, err = ane.AllocateExternalSurface(e.tr, devPath, 0, layout.packedSize, true, true)
		if err != nil {
			return err
		}
		clear(e.extEncMasks.Bytes())
		e.extEncMaskPack = true
		e.extEncMaskOff = layout.encMaskOff
		e.extConvMaskOff = layout.convMaskOff
	} else {
		e.extEncMask, err = ane.AllocateExternalSurface(e.tr, devPath, 0, e.encMaskBytes, true, true)
		if err != nil {
			return err
		}
		e.extConvMask, err = ane.AllocateExternalSurface(e.tr, devPath, 0, e.convMaskBytes, true, true)
		if err != nil {
			return err
		}
		clear(e.extEncMask.Bytes())
		clear(e.extConvMask.Bytes())
		e.extEncMaskPack = false
	}
	e.extEncProj, err = ane.AllocateExternalSurface(e.tr, devPath, 0, e.encProjBytes, true, true)
	if err != nil {
		return err
	}

	baseOpts := ane.ChainPrepareOptions{Device: devPath, InPlace: true}
	stemOutFD := e.extEncPing.FD
	stemExt := &ane.ExternalSurfaceBindings{
		Stage0Output: &stemOutFD,
	}
	stemPC, err := prepareManifestAndCheckChain(
		e.tr,
		stemCM,
		baseOpts,
		stemExt,
		"enc_stem",
		[]int{e.melBytes},
		[]int{e.encBytes},
	)
	if err != nil {
		return err
	}
	e.encStem = stemPC
	melSl, ok := stemPC.InputSlice(0)
	if !ok || len(melSl) != e.melBytes {
		return fmt.Errorf("enc_stem missing direct in-place mel surface")
	}
	e.melSurf = melSl

	e.encoderChunks = make([]encoderChunkRuntime, 0, len(e.manifest.EncoderChunks))
	for ci, ref := range e.manifest.EncoderChunks {
		label := fmt.Sprintf("encoder_chunks[%d]", ci)
		outBytes := e.encoderChunkOutputBytes(ref)
		inSurf := e.extEncPing
		outSurf := e.extEncPong
		if ci%2 == 1 {
			inSurf = e.extEncPong
			outSurf = e.extEncPing
		}
		if ci == len(e.manifest.EncoderChunks)-1 {
			outSurf = e.extEncProj
		}

		inMap := map[int]int32{0: inSurf.FD}
		if layout.packed {
			inMap[layout.maskInputSlot] = e.extEncMasks.FD
		} else {
			inMap[layout.encMaskSlot] = e.extEncMask.FD
			inMap[layout.convMaskSlot] = e.extConvMask.FD
		}
		outFD := outSurf.FD
		chunkExt := &ane.ExternalSurfaceBindings{
			Stage0Inputs: inMap,
			Stage0Output: &outFD,
		}
		pc, err := prepareManifestAndCheckChain(
			e.tr,
			chunkCMs[ci],
			baseOpts,
			chunkExt,
			label,
			[]int{e.encBytes, e.encMaskBytes, e.convMaskBytes},
			[]int{outBytes},
		)
		if err != nil {
			return err
		}
		e.encoderChunks = append(e.encoderChunks, encoderChunkRuntime{
			ref:     ref,
			chain:   pc,
			inputs:  make([][]byte, 3),
			outputs: make([][]byte, 1),
		})
	}

	e.extEncodeActive = true
	return nil
}

func (e *ParakeetEngine) unloadEncodeChains() error {
	var firstErr error
	for i := len(e.encoderChunks) - 1; i >= 0; i-- {
		closeChain(&e.encoderChunks[i].chain, &firstErr)
	}
	closeChain(&e.encStem, &firstErr)
	closeExtSurf(&e.extEncProj, &firstErr)
	closeExtSurf(&e.extConvMask, &firstErr)
	closeExtSurf(&e.extEncMask, &firstErr)
	closeExtSurf(&e.extEncMasks, &firstErr)
	closeExtSurf(&e.extEncPong, &firstErr)
	closeExtSurf(&e.extEncPing, &firstErr)
	e.encoderChunks = nil
	e.melSurf = nil
	e.encStemIn = nil
	e.encStemOut = nil
	e.encodeLoaded = false
	e.extEncodeActive = false
	e.extEncMaskPack = false
	e.activeEncProj = e.encProjBuf
	return firstErr
}

type extDecodeLayout struct {
	packedSlot  int
	packedBytes int
	inOffs      [3]int // c0, h1, c1 offsets inside packed input
	outTotal    int
	stateOffs   [4]int // h0_out, c0_out, h1_out, c1_out offsets inside pred output
}

func inspectExtDecodeLayout(predCM, jointCM *ane.ChainManifest, predBytes, stateBytes int) (extDecodeLayout, bool) {
	if predCM == nil || jointCM == nil || len(predCM.Stages) != 1 || len(jointCM.Stages) != 1 {
		return extDecodeLayout{}, false
	}
	if jointCM.RequiresNeNormInputs || len(predCM.Outputs) != 5 || len(jointCM.Outputs) != 1 {
		return extDecodeLayout{}, false
	}
	pIns := predCM.Stages[0].Inputs
	jIns := jointCM.Stages[0].Inputs
	if len(pIns) != 3 || len(jIns) != 2 {
		return extDecodeLayout{}, false
	}
	if pIns[0].From != "input" || pIns[0].Index != 0 || pIns[1].From != "input" || pIns[1].Index != 1 {
		return extDecodeLayout{}, false
	}
	if pIns[2].From != "packed" || len(pIns[2].Slots) != 3 {
		return extDecodeLayout{}, false
	}
	if jIns[0].From != "input" || jIns[0].Index != 0 || jIns[1].From != "input" || jIns[1].Index != 1 {
		return extDecodeLayout{}, false
	}
	var lay extDecodeLayout
	lay.packedSlot = 2
	seenIn := [3]bool{}
	for _, sl := range pIns[2].Slots {
		if sl.From != "input" || sl.Index < 2 || sl.Index > 4 || sl.Bytes != stateBytes {
			return extDecodeLayout{}, false
		}
		lay.inOffs[sl.Index-2] = sl.DstOffset
		seenIn[sl.Index-2] = true
		if end := sl.DstOffset + sl.Bytes; end > lay.packedBytes {
			lay.packedBytes = end
		}
	}
	if !seenIn[0] || !seenIn[1] || !seenIn[2] || lay.packedBytes <= 0 {
		return extDecodeLayout{}, false
	}

	if predCM.Stages[0].Manifest == "" {
		return extDecodeLayout{}, false
	}
	metaPath := predCM.Stages[0].Manifest
	if predCM.BaseDir != "" && metaPath[0] != '/' {
		metaPath = predCM.BaseDir + "/" + metaPath
	}
	stMeta, err := ane.LoadStageManifestMeta(metaPath)
	if err != nil || len(stMeta.Outputs) != 5 {
		return extDecodeLayout{}, false
	}
	// pred_u must sit at byte offset 0 so joint_step can alias the same external surface directly.
	if stMeta.Outputs[0].Offset != 0 || stMeta.Outputs[0].Bytes != predBytes {
		return extDecodeLayout{}, false
	}
	maxOut := stMeta.Outputs[0].End
	for i := 0; i < 4; i++ {
		lo := stMeta.Outputs[i+1]
		if lo.Bytes != stateBytes {
			return extDecodeLayout{}, false
		}
		lay.stateOffs[i] = lo.Offset
		if lo.End > maxOut {
			maxOut = lo.End
		}
	}
	lay.outTotal = maxOut
	return lay, true
}

// loadDecodeChains prepares the 2-stage TDT decoder (pred_step + joint_step) atomically
// with zero-copy InputSlice/OutputSlice and optional external dma-buf bindings and full
// LIFO rollback on error.
func (e *ParakeetEngine) loadDecodeChains() error {
	loaded := false
	defer func() {
		if !loaded {
			_ = e.unloadDecodeChains()
		}
	}()

	m := e.manifest
	predCM, err := ane.LoadChainManifest(m.ResolvePath(m.PredStep.Chain))
	if err != nil {
		return fmt.Errorf("pred_step load chain manifest: %w", err)
	}
	jointCM, err := ane.LoadChainManifest(m.ResolvePath(m.JointStep.Chain))
	if err != nil {
		return fmt.Errorf("joint_step load chain manifest: %w", err)
	}

	if e.prepOpts.InPlace {
		if lay, ok := inspectExtDecodeLayout(predCM, jointCM, e.predBytes, e.stateBytes); ok {
			if supported, devPath, probeErr := ane.ProbeExternalSurfaces(e.tr, e.prepOpts.Device, 0); probeErr == nil && supported {
				if err := e.loadDecodeChainsExternal(devPath, predCM, jointCM, lay); err == nil {
					e.decodeLoaded = true
					loaded = true
					return nil
				} else {
					_ = e.unloadDecodeChains()
					return err
				}
			}
		}
	}

	predPC, err := prepareManifestAndCheckChain(
		e.tr,
		predCM,
		e.prepOpts,
		nil,
		"pred_step",
		[]int{e.stateBytes, e.stateBytes, e.stateBytes, e.stateBytes, e.stateBytes},
		[]int{e.predBytes, e.stateBytes, e.stateBytes, e.stateBytes, e.stateBytes},
	)
	if err != nil {
		return err
	}
	e.predStep = predPC

	jointPC, err := prepareManifestAndCheckChain(
		e.tr,
		jointCM,
		e.prepOpts,
		nil,
		"joint_step",
		[]int{e.predBytes, e.predBytes},
		[]int{e.logitsBytes},
	)
	if err != nil {
		return err
	}
	e.jointStep = jointPC

	// Bind zero-copy InputSlices only after both chains succeed so a partial failure
	// never leaves dangling mmap references.
	e.predX = bindOrAllocInputSurface(predPC, 0, e.stateBytes)
	e.predH0In = bindOrAllocInputSurface(predPC, 1, e.stateBytes)
	e.predC0In = bindOrAllocInputSurface(predPC, 2, e.stateBytes)
	e.predH1In = bindOrAllocInputSurface(predPC, 3, e.stateBytes)
	e.predC1In = bindOrAllocInputSurface(predPC, 4, e.stateBytes)

	e.jointEncT = bindOrAllocInputSurface(jointPC, 0, e.predBytes)
	e.jointPredU = bindOrAllocInputSurface(jointPC, 1, e.predBytes)

	e.predIn = [][]byte{e.predX, e.predH0In, e.predC0In, e.predH1In, e.predC1In}
	// pred_step writes pred_u directly into joint_step's input[1] surface (zero copy).
	e.predOut = [][]byte{e.jointPredU, e.predH0Out, e.predC0Out, e.predH1Out, e.predC1Out}
	e.jointIn = [][]byte{e.jointEncT, e.jointPredU}
	e.jointOut = [][]byte{e.jointLogitsBuf}

	// Enable zero-copy ExecDirect on joint_step whenever both inputs and logits output
	// are directly mmapped in-place surfaces (eliminates 512 KiB logits memcpy per step).
	if jointPC.InPlace() && jointPC.StageCount() == 1 && !jointPC.RequiresNeNormInputs() {
		if in0, ok0 := jointPC.InputSlice(0); ok0 && len(in0) == e.predBytes {
			if in1, ok1 := jointPC.InputSlice(1); ok1 && len(in1) == e.predBytes {
				if out0, okOut := jointPC.OutputSlice(0); okOut && len(out0) == e.logitsBytes {
					e.jointDirectExec = true
					e.jointLogitsView = out0
				}
			}
		}
	}

	e.decodeLoaded = true
	loaded = true
	return nil
}

func (e *ParakeetEngine) loadDecodeChainsExternal(
	devPath string,
	predCM, jointCM *ane.ChainManifest,
	lay extDecodeLayout,
) error {
	var err error
	e.extPredPacked, err = ane.AllocateExternalSurface(e.tr, devPath, 0, lay.packedBytes, true, true)
	if err != nil {
		return err
	}
	e.extPredOut, err = ane.AllocateExternalSurface(e.tr, devPath, 0, lay.outTotal, true, true)
	if err != nil {
		return err
	}
	clear(e.extPredPacked.Bytes())
	clear(e.extPredOut.Bytes())

	predOutFD := e.extPredOut.FD
	baseOpts := ane.ChainPrepareOptions{Device: devPath, InPlace: true}
	predExt := &ane.ExternalSurfaceBindings{
		Stage0Inputs: map[int]int32{lay.packedSlot: e.extPredPacked.FD},
		Stage0Output: &predOutFD,
	}
	predPC, err := prepareManifestAndCheckChain(
		e.tr,
		predCM,
		baseOpts,
		predExt,
		"pred_step",
		[]int{e.stateBytes, e.stateBytes, e.stateBytes, e.stateBytes, e.stateBytes},
		[]int{e.predBytes, e.stateBytes, e.stateBytes, e.stateBytes, e.stateBytes},
	)
	if err != nil {
		return err
	}
	e.predStep = predPC

	jointExt := &ane.ExternalSurfaceBindings{
		Stage0Inputs: map[int]int32{1: e.extPredOut.FD},
	}
	jointPC, err := prepareManifestAndCheckChain(
		e.tr,
		jointCM,
		baseOpts,
		jointExt,
		"joint_step",
		[]int{e.predBytes, e.predBytes},
		[]int{e.logitsBytes},
	)
	if err != nil {
		return err
	}
	e.jointStep = jointPC

	predX, okX := predPC.InputSlice(0)
	predH0, okH0 := predPC.InputSlice(1)
	jointEncT, okEnc := jointPC.InputSlice(0)
	logitsView, okLog := jointPC.OutputSlice(0)
	if !okX || !okH0 || !okEnc || !okLog || jointPC.RequiresNeNormInputs() {
		return fmt.Errorf("external decode direct surface views unavailable")
	}
	clear(predX)
	clear(predH0)
	clear(jointEncT)

	e.predX = predX
	e.predH0In = predH0
	e.jointEncT = jointEncT
	e.jointPredU = e.extPredOut.Bytes()[:e.predBytes:e.predBytes]
	e.jointLogitsView = logitsView
	e.extPredInOffs = lay.inOffs
	e.extPredStateOffs = lay.stateOffs
	e.extDecodeActive = true
	e.jointDirectExec = true
	return nil
}

func (e *ParakeetEngine) unloadDecodeChains() error {
	var firstErr error
	closeChain(&e.jointStep, &firstErr)
	closeChain(&e.predStep, &firstErr)
	closeExtSurf(&e.extPredOut, &firstErr)
	closeExtSurf(&e.extPredPacked, &firstErr)
	e.predX = nil
	e.predH0In = nil
	e.predC0In = nil
	e.predH1In = nil
	e.predC1In = nil
	e.jointEncT = nil
	e.jointPredU = nil
	e.predIn = nil
	e.predOut = nil
	e.jointIn = nil
	e.jointOut = nil
	e.jointLogitsView = nil
	e.jointDirectExec = false
	e.extDecodeActive = false
	e.decodeLoaded = false
	return firstErr
}

func (e *ParakeetEngine) ensureDecodePhase() error {
	if e.decodeLoaded {
		return nil
	}
	t0 := time.Now()
	if e.encodeLoaded {
		if err := e.unloadEncodeChains(); err != nil {
			return fmt.Errorf("unload encode phase for decode: %w", err)
		}
	}
	if err := e.loadDecodeChains(); err != nil {
		return fmt.Errorf("load decode phase: %w", err)
	}
	e.phaseSwapDur += time.Since(t0)
	return nil
}

// encodeMelStreaming executes enc_stem and each encoder chunk one chain at a time
// (prepare -> StepInto -> Close), allowing 24-layer FastConformer encoders (25 stages)
// to stream cleanly across H17's 13-program simultaneous slot limit without ENOSPC.
func (e *ParakeetEngine) encodeMelStreaming(mel []float32) error {
	e.encStemDur = 0
	e.encChunksDur = 0
	m := e.manifest

	// 1. enc_stem
	tSwap := time.Now()
	stemPC, err := prepareAndCheckChain(
		e.tr,
		m.ResolvePath(m.EncStem.Chain),
		e.prepOpts,
		"enc_stem",
		[]int{e.melBytes},
		[]int{e.encBytes},
	)
	if err != nil {
		return err
	}
	e.phaseSwapDur += time.Since(tSwap)

	melSurf := bindOrAllocInputSurface(stemPC, 0, e.melBytes)
	if err := PackMelSurface(melSurf, mel, m.TMel, m.Mel.NumMelBins); err != nil {
		_ = stemPC.Close()
		return err
	}
	tStem := time.Now()
	_, stepErr := stemPC.StepInto([][]byte{melSurf}, [][]byte{e.encBufA})
	e.encStemDur = time.Since(tStem)
	tSwap = time.Now()
	closeErr := stemPC.Close()
	e.phaseSwapDur += time.Since(tSwap)
	if stepErr != nil {
		return fmt.Errorf("enc_stem step: %w", stepErr)
	}
	if closeErr != nil {
		return fmt.Errorf("close enc_stem: %w", closeErr)
	}
	canonicalizeFP16Bytes(e.encBufA)

	// 2. encoder_chunks (one chain resident at a time)
	curIn, curOut := e.encBufA, e.encBufB
	for ci, ref := range m.EncoderChunks {
		label := fmt.Sprintf("encoder_chunks[%d]", ci)
		outBytes := e.encoderChunkOutputBytes(ref)
		outBuf := curOut
		if ref.IncludesJointEnc {
			outBuf = e.encProjBuf
		}

		tSwap = time.Now()
		pc, err := prepareAndCheckChain(
			e.tr,
			m.ResolvePath(ref.Chain),
			e.prepOpts,
			label,
			[]int{e.encBytes, e.encMaskBytes, e.convMaskBytes},
			[]int{outBytes},
		)
		if err != nil {
			return err
		}
		e.phaseSwapDur += time.Since(tSwap)

		tEnc := time.Now()
		_, stepErr = pc.StepInto([][]byte{curIn, e.encMask, e.convMask}, [][]byte{outBuf})
		e.encChunksDur += time.Since(tEnc)
		tSwap = time.Now()
		closeErr = pc.Close()
		e.phaseSwapDur += time.Since(tSwap)
		if stepErr != nil {
			return fmt.Errorf("%s step: %w", label, stepErr)
		}
		if closeErr != nil {
			return fmt.Errorf("close %s: %w", label, closeErr)
		}
		canonicalizeFP16Bytes(outBuf)
		if !ref.IncludesJointEnc {
			curIn, curOut = curOut, curIn
		}
	}
	return nil
}

// Close releases all PreparedChains in strict LIFO order. Close is idempotent.
func (e *ParakeetEngine) Close() error {
	if e == nil || e.closed {
		return nil
	}
	e.closed = true
	firstErr := e.unloadDecodeChains()
	if err := e.unloadEncodeChains(); err != nil && firstErr == nil {
		firstErr = err
	}
	return firstErr
}
