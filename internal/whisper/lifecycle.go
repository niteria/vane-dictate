package whisper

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
		pc.Close()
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

func (e *WhisperEngine) crossKVOutputSizes() []int {
	want := make([]int, 2*e.manifest.DecoderLayers)
	for li := 0; li < e.manifest.DecoderLayers; li++ {
		want[2*li] = e.crossKBytes
		want[2*li+1] = e.crossVBytes
	}
	return want
}

func (e *WhisperEngine) decoderChunkIOSizes(layerCount int) (wantIn, wantOut []int) {
	wantIn = make([]int, 2+4*layerCount)
	wantIn[0] = e.xDecBytes
	wantIn[1] = e.maskBytes
	wantOut = make([]int, 1+2*layerCount)
	wantOut[0] = e.xDecBytes
	for k := 0; k < layerCount; k++ {
		wantIn[2+4*k] = e.selfKVCacheBytes
		wantIn[3+4*k] = e.selfKVCacheBytes
		wantIn[4+4*k] = e.crossKBytes
		wantIn[5+4*k] = e.crossVBytes
		wantOut[1+2*k] = e.selfKVNewBytes
		wantOut[2+2*k] = e.selfKVNewBytes
	}
	return wantIn, wantOut
}

// loadDecodeChains prepares decoder_chunks, final_norm, and lm_head_chunks atomically.
// When syncCrossKV is true (after a phase swap), it copies e.crossKVOuts into the newly
// mapped decoder cross-KV input surfaces once so every decode step runs zero-copy.
func (e *WhisperEngine) loadDecodeChains(syncCrossKV bool) error {
	loaded := false
	defer func() {
		if !loaded {
			_ = e.unloadDecodeChains()
		}
	}()

	manifest := e.manifest
	e.decoderChunks = make([]decoderChunkRuntime, 0, len(manifest.DecoderChunks))
	for ci, ref := range manifest.DecoderChunks {
		L := ref.LayerCount
		wantIn, wantOut := e.decoderChunkIOSizes(L)
		label := fmt.Sprintf("decoder_chunks[%d]", ci)
		pc, err := prepareAndCheckChain(e.tr, manifest.ResolvePath(ref.Chain), e.prepOpts, label, wantIn, wantOut)
		if err != nil {
			return err
		}
		dc := decoderChunkRuntime{
			ref:     ref,
			chain:   pc,
			inputs:  make([][]byte, 2+4*L),
			outputs: make([][]byte, 1+2*L),
			kNew:    make([][]byte, L),
			vNew:    make([][]byte, L),
			crossK:  make([][]byte, L),
			crossV:  make([][]byte, L),
		}
		dc.inputs[1] = e.selfMask
		for k := 0; k < L; k++ {
			layer := ref.LayerStart + k
			e.selfKCache[layer] = bindOrAllocInputSurface(pc, 2+4*k, e.selfKVCacheBytes)
			e.selfVCache[layer] = bindOrAllocInputSurface(pc, 3+4*k, e.selfKVCacheBytes)
			dc.inputs[2+4*k] = e.selfKCache[layer]
			dc.inputs[3+4*k] = e.selfVCache[layer]

			crossK := bindOrAllocInputSurface(pc, 4+4*k, e.crossKBytes)
			crossV := bindOrAllocInputSurface(pc, 5+4*k, e.crossVBytes)
			dc.crossK[k] = crossK
			dc.crossV[k] = crossV
			dc.inputs[4+4*k] = crossK
			dc.inputs[5+4*k] = crossV
			if syncCrossKV {
				if e.crossKVOuts[2*layer] != nil {
					copy(crossK, e.crossKVOuts[2*layer])
				}
				if e.crossKVOuts[2*layer+1] != nil {
					copy(crossV, e.crossKVOuts[2*layer+1])
				}
			}

			dc.kNew[k] = make([]byte, e.selfKVNewBytes)
			dc.vNew[k] = make([]byte, e.selfKVNewBytes)
			dc.outputs[1+2*k] = dc.kNew[k]
			dc.outputs[2+2*k] = dc.vNew[k]
		}
		e.decoderChunks = append(e.decoderChunks, dc)
	}

	fnPC, err := prepareAndCheckChain(
		e.tr,
		manifest.ResolvePath(manifest.FinalNormChain),
		e.prepOpts,
		"final_norm_chain",
		[]int{e.xDecBytes},
		[]int{e.xDecBytes},
	)
	if err != nil {
		return err
	}
	e.finalNorm = fnPC

	e.lmHeadChunks = make([]lmHeadChunkRuntime, 0, len(manifest.LMHeadChunks))
	for ci, ref := range manifest.LMHeadChunks {
		outBytes := SurfSpan(ref.VocabCount, 1, 1)
		label := fmt.Sprintf("lm_head_chunks[%d]", ci)
		pc, err := prepareAndCheckChain(
			e.tr,
			manifest.ResolvePath(ref.Chain),
			e.prepOpts,
			label,
			[]int{e.xDecBytes},
			[]int{outBytes},
		)
		if err != nil {
			return err
		}
		outBuf := make([]byte, outBytes)
		e.lmHeadChunks = append(e.lmHeadChunks, lmHeadChunkRuntime{
			ref:    ref,
			chain:  pc,
			inputs: make([][]byte, 1),
			outBuf: outBuf,
			outs:   [][]byte{outBuf},
		})
	}

	// Bind zero-copy cross-KV output slices only after all decode chains have loaded
	// cleanly so a mid-load error never leaves dangling InputSlice references.
	if !syncCrossKV {
		for ci := range e.decoderChunks {
			dc := &e.decoderChunks[ci]
			for k := 0; k < dc.ref.LayerCount; k++ {
				layer := dc.ref.LayerStart + k
				e.crossKVOuts[2*layer] = dc.crossK[k]
				e.crossKVOuts[2*layer+1] = dc.crossV[k]
			}
		}
	}

	e.decodeLoaded = true
	loaded = true
	return nil
}

func (e *WhisperEngine) unloadDecodeChains() error {
	var firstErr error
	for i := len(e.lmHeadChunks) - 1; i >= 0; i-- {
		closeChain(&e.lmHeadChunks[i].chain, &firstErr)
	}
	closeChain(&e.finalNorm, &firstErr)
	for i := len(e.decoderChunks) - 1; i >= 0; i-- {
		closeChain(&e.decoderChunks[i].chain, &firstErr)
	}
	e.lmHeadChunks = nil
	e.decoderChunks = nil
	for i := range e.selfKCache {
		e.selfKCache[i] = nil
		e.selfVCache[i] = nil
	}
	if !e.phaseSwapped {
		for i := range e.crossKVOuts {
			e.crossKVOuts[i] = nil
		}
	}
	e.decodeLoaded = false
	return firstErr
}

// loadEncodeChains prepares encoder_stem, encoder_chunks, and cross_kv atomically.
func (e *WhisperEngine) loadEncodeChains() error {
	loaded := false
	defer func() {
		if !loaded {
			_ = e.unloadEncodeChains()
		}
	}()

	manifest := e.manifest
	stemPC, err := prepareAndCheckChain(
		e.tr,
		manifest.ResolvePath(manifest.EncoderStemChain),
		e.prepOpts,
		"encoder_stem_chain",
		[]int{e.melBytes, e.encBytes},
		[]int{e.encBytes},
	)
	if err != nil {
		return err
	}
	e.encoderStem = stemPC
	e.melSurf = bindOrAllocInputSurface(stemPC, 0, e.melBytes)
	e.encPosSurf = bindOrAllocInputSurface(stemPC, 1, e.encBytes)
	if err := PackEncPosEmbed(e.encPosSurf, e.encPosRaw, manifest.DModel, manifest.MaxSourcePositions); err != nil {
		return err
	}
	e.encStemIn = [][]byte{e.melSurf, e.encPosSurf}
	e.encStemOut = [][]byte{e.encBufA}

	e.encoderChunks = make([]encoderChunkRuntime, 0, len(manifest.EncoderChunks))
	for ci, ref := range manifest.EncoderChunks {
		label := fmt.Sprintf("encoder_chunks[%d]", ci)
		pc, err := prepareAndCheckChain(
			e.tr,
			manifest.ResolvePath(ref.Chain),
			e.prepOpts,
			label,
			[]int{e.encBytes},
			[]int{e.encBytes},
		)
		if err != nil {
			return err
		}
		e.encoderChunks = append(e.encoderChunks, encoderChunkRuntime{
			ref:     ref,
			chain:   pc,
			inputs:  make([][]byte, 1),
			outputs: make([][]byte, 1),
		})
	}

	crossPC, err := prepareAndCheckChain(
		e.tr,
		manifest.ResolvePath(manifest.CrossKVChain),
		e.prepOpts,
		"cross_kv_chain",
		[]int{e.encBytes},
		e.crossKVOutputSizes(),
	)
	if err != nil {
		return err
	}
	e.crossKV = crossPC
	e.encodeLoaded = true
	loaded = true
	return nil
}

func (e *WhisperEngine) unloadEncodeChains() error {
	var firstErr error
	closeChain(&e.crossKV, &firstErr)
	for i := len(e.encoderChunks) - 1; i >= 0; i-- {
		closeChain(&e.encoderChunks[i].chain, &firstErr)
	}
	closeChain(&e.encoderStem, &firstErr)
	e.encoderChunks = nil
	e.melSurf = nil
	e.encPosSurf = nil
	e.encStemIn = nil
	e.encStemOut = nil
	e.encodeLoaded = false
	return firstErr
}

func (e *WhisperEngine) allocHeapCrossKVBuffers() {
	for li := 0; li < e.manifest.DecoderLayers; li++ {
		e.crossKVOuts[2*li] = make([]byte, e.crossKBytes)
		e.crossKVOuts[2*li+1] = make([]byte, e.crossVBytes)
	}
}

func (e *WhisperEngine) ensureDecodePhase() error {
	if e.decodeLoaded {
		return nil
	}
	t0 := time.Now()
	if e.encodeLoaded {
		if err := e.unloadEncodeChains(); err != nil {
			return fmt.Errorf("unload encode phase for decode: %w", err)
		}
	}
	if err := e.loadDecodeChains(true); err != nil {
		return fmt.Errorf("load decode phase: %w", err)
	}
	e.phaseSwapDur += time.Since(t0)
	return nil
}

// encodeMelStreaming executes encoder_stem, each encoder chunk, and cross_kv one chain at
// a time (prepare -> StepInto -> Close) so models whose encoder exceeds the ANE slot limit
// (e.g. Whisper-Base's 14 encoder stages on 13-slot H17) run cleanly without ENOSPC.
func (e *WhisperEngine) encodeMelStreaming(mel []float32) error {
	e.encStemDur = 0
	e.encChunksDur = 0
	e.crossKVDur = 0
	m := e.manifest
	wMel := 2 * m.MaxSourcePositions

	// 1. encoder_stem
	tSwap := time.Now()
	stemPC, err := prepareAndCheckChain(
		e.tr,
		m.ResolvePath(m.EncoderStemChain),
		e.prepOpts,
		"encoder_stem_chain",
		[]int{e.melBytes, e.encBytes},
		[]int{e.encBytes},
	)
	if err != nil {
		return err
	}
	e.phaseSwapDur += time.Since(tSwap)

	melSurf := bindOrAllocInputSurface(stemPC, 0, e.melBytes)
	encPosSurf := bindOrAllocInputSurface(stemPC, 1, e.encBytes)
	if err := PackMelSurface(melSurf, mel, m.NumMelBins, wMel); err != nil {
		_ = stemPC.Close()
		return err
	}
	if err := PackEncPosEmbed(encPosSurf, e.encPosRaw, m.DModel, m.MaxSourcePositions); err != nil {
		_ = stemPC.Close()
		return err
	}
	tStem := time.Now()
	_, stepErr := stemPC.StepInto([][]byte{melSurf, encPosSurf}, [][]byte{e.encBufA})
	e.encStemDur = time.Since(tStem)
	tSwap = time.Now()
	closeErr := stemPC.Close()
	e.phaseSwapDur += time.Since(tSwap)
	if stepErr != nil {
		return fmt.Errorf("encoder_stem step: %w", stepErr)
	}
	if closeErr != nil {
		return fmt.Errorf("close encoder_stem: %w", closeErr)
	}
	canonicalizeFP16Bytes(e.encBufA)

	// 2. encoder_chunks (one chain resident at a time)
	curIn, curOut := e.encBufA, e.encBufB
	for ci, ref := range m.EncoderChunks {
		label := fmt.Sprintf("encoder_chunks[%d]", ci)
		tSwap = time.Now()
		pc, err := prepareAndCheckChain(
			e.tr,
			m.ResolvePath(ref.Chain),
			e.prepOpts,
			label,
			[]int{e.encBytes},
			[]int{e.encBytes},
		)
		if err != nil {
			return err
		}
		e.phaseSwapDur += time.Since(tSwap)

		tEnc := time.Now()
		_, stepErr = pc.StepInto([][]byte{curIn}, [][]byte{curOut})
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
		canonicalizeFP16Bytes(curOut)
		curIn, curOut = curOut, curIn
	}

	// 3. cross_kv
	tSwap = time.Now()
	crossPC, err := prepareAndCheckChain(
		e.tr,
		m.ResolvePath(m.CrossKVChain),
		e.prepOpts,
		"cross_kv_chain",
		[]int{e.encBytes},
		e.crossKVOutputSizes(),
	)
	if err != nil {
		return err
	}
	e.phaseSwapDur += time.Since(tSwap)

	tXKV := time.Now()
	_, stepErr = crossPC.StepInto([][]byte{curIn}, e.crossKVOuts)
	e.crossKVDur = time.Since(tXKV)
	tSwap = time.Now()
	closeErr = crossPC.Close()
	e.phaseSwapDur += time.Since(tSwap)
	if stepErr != nil {
		return fmt.Errorf("cross_kv step: %w", stepErr)
	}
	if closeErr != nil {
		return fmt.Errorf("close cross_kv: %w", closeErr)
	}
	for _, buf := range e.crossKVOuts {
		canonicalizeFP16Bytes(buf)
	}
	return nil
}

// Close releases all PreparedChains in strict LIFO order. Close is idempotent.
func (e *WhisperEngine) Close() error {
	if e == nil || e.closed {
		return nil
	}
	e.closed = true
	firstErr := e.unloadEncodeChains()
	if err := e.unloadDecodeChains(); err != nil && firstErr == nil {
		firstErr = err
	}
	e.selfKCache = nil
	e.selfVCache = nil
	e.crossKVOuts = nil
	return firstErr
}
