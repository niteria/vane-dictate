package moonshine

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"strings"
	"syscall"
	"time"

	"github.com/aurora-silicon/vane/pkg/ane"
	"github.com/aurora-silicon/vane/pkg/fp16"
	"github.com/niteria/vane-dictate/internal/tokenizer"
)

// EngineOptions configures device selection and surface execution mode for MoonshineEngine.
type EngineOptions struct {
	Device  string
	InPlace bool
}

// TranscribeConfig configures Moonshine decoding limits.
type TranscribeConfig struct {
	MaxTokens int
}

// TranscribeResult summarizes one full Moonshine transcription run.
type TranscribeResult struct {
	Text            string  `json:"text"`
	GeneratedTokens []int32 `json:"generated_tokens"`
	StopReason      string  `json:"stop_reason"`
	ResidencyMode   string  `json:"residency_mode"`
	AudioDurationS  float64 `json:"audio_duration_s"`
	ValidEncLen     int     `json:"valid_enc_len"`
	SEnc            int     `json:"s_enc"`
	FrameMS         float64 `json:"frame_ms"`
	EncoderStemMS   float64 `json:"encoder_stem_ms"`
	EncoderMS       float64 `json:"encoder_ms"`
	CrossKVMS       float64 `json:"cross_kv_ms"`
	PhaseSwapMS     float64 `json:"phase_swap_ms,omitempty"`
	DecodeMS        float64 `json:"decode_ms"`
	DecodeLayersMS  float64 `json:"decode_layers_ms"`
	FinalNormMS     float64 `json:"final_norm_ms"`
	LMHeadMS        float64 `json:"lm_head_ms"`
	TotalMS         float64 `json:"total_ms"`
	DecodeSteps     int     `json:"decode_steps"`
	GeneratedCount  int     `json:"generated_count"`
	DecodeTokS      float64 `json:"decode_tok_s"`
	DecodeMSPerTok  float64 `json:"decode_ms_per_tok"`
	RTF             float64 `json:"rtf"`
	RealtimeFactor  float64 `json:"realtime_factor"`
}

type encoderChunkRuntime struct {
	ref     LayerChunkRef
	chain   *ane.PreparedChain
	inputs  [][]byte
	outputs [][]byte
}

type decoderChunkRuntime struct {
	ref     LayerChunkRef
	chain   *ane.PreparedChain
	inputs  [][]byte
	outputs [][]byte
	kNew    [][]byte
	vNew    [][]byte
	crossK  [][]byte
	crossV  [][]byte
}

type lmHeadChunkRuntime struct {
	ref    LmHeadChunkRef
	chain  *ane.PreparedChain
	inputs [][]byte
	outBuf []byte
	outs   [][]byte
}

// MoonshineEngine executes end-to-end UsefulSensors Moonshine speech recognition using
// persistent ANE PreparedChains for encoder_stem, encoder_chunks, cross_kv, decoder_chunks,
// final_norm, and lm_head_chunks. If simultaneous residency hits hardware slot limits
// (ENOSPC on LOAD), MoonshineEngine transparently switches to phase-swapped encode/decode
// (and streaming encode if needed) with full atomic LIFO rollback on errors.
type MoonshineEngine struct {
	tr       ane.Transport
	prepOpts ane.ChainPrepareOptions
	manifest *MoonshineManifest
	tok      *tokenizer.Tokenizer

	embed    []byte   // [vocab_size, d_model] raw FP16 (-0.0 canonicalized)
	ropeCos  [][]byte // [max_dec_len] each [1, 1, rotary_dim/2, 1] ANE surface
	ropeSin  [][]byte // [max_dec_len] each [1, 1, rotary_dim/2, 1] ANE surface
	maskFP16 uint16

	// Precomputed surface byte sizes.
	audioFramesBytes int
	encBytes         int
	encMaskBytes     int
	xDecBytes        int
	ropeBytes        int
	selfMaskBytes    int
	selfKVCacheBytes int
	selfKVNewBytes   int
	crossKBytes      int
	crossVBytes      int

	// Phase 1 (encode) chains.
	encoderStem   *ane.PreparedChain
	encoderChunks []encoderChunkRuntime
	crossKV       *ane.PreparedChain
	encodeLoaded  bool

	// Phase 2 (decode) chains.
	decoderChunks []decoderChunkRuntime
	finalNorm     *ane.PreparedChain
	lmHeadChunks  []lmHeadChunkRuntime
	decodeLoaded  bool

	// Dynamic residency flags triggered automatically on ENOSPC.
	phaseSwapped bool
	streamEncode bool

	// Encoder & cross-KV buffers.
	audioFramesSurf []byte
	encStemIn       [][]byte
	encStemOut      [][]byte
	encBufA         []byte
	encBufB         []byte
	encMask         []byte
	crossKVIn       [][]byte
	crossKVOuts     [][]byte // length 2*decoder_layers: [k_enc_0, v_enc_0, ...]
	frameDur        time.Duration
	encStemDur      time.Duration
	encChunksDur    time.Duration
	crossKVDur      time.Duration
	phaseSwapDur    time.Duration

	// Persistent decoder self-KV caches [decoder_layers], each [1, H, max_dec_len-1, head_dim].
	selfKCache [][]byte
	selfVCache [][]byte

	// Reusable decoder step buffers (zero per-token heap allocations during decode).
	xBufA           []byte
	xBufB           []byte
	selfMask        []byte
	finalNormIn     [][]byte
	finalNormOut    [][]byte
	decodeLayersDur time.Duration
	finalNormDur    time.Duration
	lmHeadDur       time.Duration

	logits      []float32
	step0Logits []float32
	pos         int
	closed      bool
}

// canonicalizeFP16 maps IEEE-754 binary16 -0.0 (0x8000) to +0.0 (0x0000) so
// ANE chains with requires_ne_norm_inputs=true never reject negative-zero inputs.
func canonicalizeFP16(u uint16) uint16 {
	if u == fp16.NegZero {
		return fp16.PosZero
	}
	return u
}

func canonicalizeFP16Bytes(buf []byte) {
	for i := 0; i+1 < len(buf); i += 2 {
		if buf[i] == 0x00 && buf[i+1] == 0x80 {
			buf[i+1] = 0x00
		}
	}
}

// BuildDecoderRoPETables precomputes half-split partial RoPE [1, 1, rotary_dim/2, 1]
// ANE FP16 surfaces for every decoder position pos in [0..maxDecLen-1], matching
// compute_rope_cos_sin in scripts/export_moonshine.py with -0.0 -> +0.0 canonicalization.
func BuildDecoderRoPETables(maxDecLen, rotaryDim, rawRotaryDim int, ropeTheta float64) (cosTables, sinTables [][]byte) {
	halfR := rotaryDim / 2
	surfBytes := SurfSpan(1, halfR, 1)
	invFreq := make([]float64, halfR)
	for i := 0; i < halfR; i++ {
		invFreq[i] = 1.0 / math.Pow(ropeTheta, float64(2*i)/float64(rawRotaryDim))
	}
	cosTables = make([][]byte, maxDecLen)
	sinTables = make([][]byte, maxDecLen)
	for pos := 0; pos < maxDecLen; pos++ {
		cBuf := make([]byte, surfBytes)
		sBuf := make([]byte, surfBytes)
		p := float64(pos)
		for i := 0; i < halfR; i++ {
			angle := invFreq[i] * p
			cU := canonicalizeFP16(fp16.FromFloat32(float32(math.Cos(angle))))
			sU := canonicalizeFP16(fp16.FromFloat32(float32(math.Sin(angle))))
			binary.LittleEndian.PutUint16(cBuf[i*RowAlignBytes:], cU)
			binary.LittleEndian.PutUint16(sBuf[i*RowAlignBytes:], sU)
		}
		cosTables[pos] = cBuf
		sinTables[pos] = sBuf
	}
	return cosTables, sinTables
}

// PackDecoderTokenInput packs FP16 embed[tokenID] into a [1, dModel, 1, 1] ANE surface,
// canonicalizing -0.0 (0x8000) to +0.0.
func PackDecoderTokenInput(dst []byte, embed []byte, tokenID int32, dModel int) error {
	if tokenID < 0 {
		return fmt.Errorf("token id %d out of range", tokenID)
	}
	rowBytes := dModel * 2
	tokOff := int(tokenID) * rowBytes
	if tokOff+rowBytes > len(embed) {
		return fmt.Errorf("token id %d exceeds embedding table (%d bytes)", tokenID, len(embed))
	}
	wantDst := SurfSpan(dModel, 1, 1)
	if len(dst) != wantDst {
		return fmt.Errorf("decoder x surface size %d != expected %d", len(dst), wantDst)
	}
	clear(dst)
	for d := 0; d < dModel; d++ {
		u := canonicalizeFP16(binary.LittleEndian.Uint16(embed[tokOff+2*d:]))
		binary.LittleEndian.PutUint16(dst[d*RowAlignBytes:], u)
	}
	return nil
}

// FillEncMask builds the [1, 1, 1, sEnc] encoder & cross-attention mask:
// 0.0 at [0..validEncLen-1], maskFP16 at [validEncLen..sEnc-1].
func FillEncMask(dst []byte, validEncLen, sEnc int, maskFP16 uint16) {
	maskFP16 = canonicalizeFP16(maskFP16)
	clear(dst)
	if validEncLen < 1 {
		validEncLen = 1
	}
	if validEncLen > sEnc {
		validEncLen = sEnc
	}
	for col := validEncLen; col < sEnc; col++ {
		binary.LittleEndian.PutUint16(dst[2*col:], maskFP16)
	}
}

// FillDecodeMask builds the [1, 1, 1, maxDecLen] causal self-attention mask for decode position pos:
// 0.0 at [0..pos-1] and maxDecLen-1 (the newly concatenated current token),
// maskFP16 at [pos..maxDecLen-2].
func FillDecodeMask(dst []byte, pos, maxDecLen int, maskFP16 uint16) {
	maskFP16 = canonicalizeFP16(maskFP16)
	clear(dst)
	for col := pos; col < maxDecLen-1; col++ {
		binary.LittleEndian.PutUint16(dst[2*col:], maskFP16)
	}
}

// WriteKVDecodeSlot writes one newly computed KV token [1, H, 1, headDim] into slot pos
// of the persistent self-KV cache [1, H, cacheSlots, headDim], canonicalizing -0.0 -> +0.0.
func WriteKVDecodeSlot(cache, newKV []byte, pos, numHeads, cacheSlots, headDim int) {
	if pos < 0 || pos >= cacheSlots {
		return
	}
	rowStride := SurfRow(headDim)
	cachePlane := SurfPlane(cacheSlots, headDim)
	copyBytes := 2 * headDim
	for h := 0; h < numHeads; h++ {
		srcOff := h * rowStride
		dstOff := h*cachePlane + pos*rowStride
		copy(cache[dstOff:dstOff+copyBytes], newKV[srcOff:srcOff+copyBytes])
		canonicalizeFP16Bytes(cache[dstOff : dstOff+copyBytes])
	}
}

// UnpackLMHeadChunk unpacks FP16 logits from a [1, vocabCount, 1, 1] ANE surface
// into logits[vocabStart : vocabStart+vocabCount].
func UnpackLMHeadChunk(logits []float32, chunkOut []byte, vocabStart, vocabCount int) {
	for v := 0; v < vocabCount; v++ {
		u := binary.LittleEndian.Uint16(chunkOut[v*RowAlignBytes:])
		logits[vocabStart+v] = fp16.ToFloat32(u)
	}
}

// GreedyArgmax returns the lowest index with the maximum non-NaN, non-(-Inf) logit value.
// Returns an error if logits is empty or every entry is NaN or -Inf.
func GreedyArgmax(logits []float32) (int32, error) {
	bestID := int32(0)
	bestVal := float32(math.Inf(-1))
	found := false
	for i, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), -1) {
			continue
		}
		if !found || v > bestVal {
			bestVal = v
			bestID = int32(i)
			found = true
		}
	}
	if !found {
		return 0, errors.New("no valid logit available (all NaN or -Inf)")
	}
	return bestID, nil
}

// ErrNoMatchingDevice is returned when no compatible Linux accel/ane device is available.
var ErrNoMatchingDevice = ane.ErrNoMatchingDevice

// Open loads a Moonshine model bundle using the Linux accel/ane transport.
func Open(modelPath string, opts EngineOptions) (*MoonshineEngine, error) {
	return OpenMoonshineEngine(ane.LinuxTransport{}, modelPath, opts)
}

// OpenMoonshineEngine loads a Moonshine model bundle, validates weights and chain surface
// geometries, prepares persistent ANE chains atomically (with LIFO rollback on error),
// and falls back to phase-swapped encode/decode if simultaneous residency hits ENOSPC.
func OpenMoonshineEngine(tr ane.Transport, modelPath string, opts EngineOptions) (*MoonshineEngine, error) {
	if tr == nil {
		return nil, errors.New("nil ane.Transport")
	}
	manifest, err := LoadMoonshineManifest(modelPath)
	if err != nil {
		return nil, err
	}
	tok, err := tokenizer.Load(manifest.ResolvePath(manifest.TokenizerPath))
	if err != nil {
		return nil, err
	}

	embedPath := manifest.ResolvePath(manifest.EmbedPath)
	embed, err := os.ReadFile(embedPath)
	if err != nil {
		return nil, fmt.Errorf("read embed table %q: %w", embedPath, err)
	}
	wantEmbedBytes := manifest.VocabSize * manifest.DModel * 2
	if len(embed) != wantEmbedBytes {
		return nil, fmt.Errorf("embed table %q size %d != expected %d", embedPath, len(embed), wantEmbedBytes)
	}
	canonicalizeFP16Bytes(embed)

	cosTables, sinTables := BuildDecoderRoPETables(
		manifest.MaxDecLen, manifest.RotaryDim, manifest.RawRotaryDim, manifest.RopeTheta,
	)

	dModel := manifest.DModel
	sEnc := manifest.SEnc
	maxDecLen := manifest.MaxDecLen
	nHeads := manifest.NumHeads
	headDim := manifest.HeadDim
	halfR := manifest.RotaryDim / 2

	e := &MoonshineEngine{
		tr:               tr,
		prepOpts:         ane.ChainPrepareOptions{Device: opts.Device, InPlace: opts.InPlace},
		manifest:         manifest,
		tok:              tok,
		embed:            embed,
		ropeCos:          cosTables,
		ropeSin:          sinTables,
		maskFP16:         canonicalizeFP16(fp16.FromFloat32(manifest.EffectiveMaskValue())),
		audioFramesBytes: SurfSpan(manifest.Conv1Kernel, 1, manifest.T1Frames),
		encBytes:         SurfSpan(dModel, 1, sEnc),
		encMaskBytes:     SurfRow(sEnc),
		xDecBytes:        SurfSpan(dModel, 1, 1),
		ropeBytes:        SurfSpan(1, halfR, 1),
		selfMaskBytes:    SurfRow(maxDecLen),
		selfKVCacheBytes: SurfSpan(nHeads, maxDecLen-1, headDim),
		selfKVNewBytes:   SurfSpan(nHeads, 1, headDim),
		crossKBytes:      SurfSpan(nHeads, headDim, sEnc),
		crossVBytes:      SurfSpan(nHeads, sEnc, headDim),
		selfKCache:       make([][]byte, manifest.DecoderLayers),
		selfVCache:       make([][]byte, manifest.DecoderLayers),
		crossKVOuts:      make([][]byte, 2*manifest.DecoderLayers),
		logits:           make([]float32, manifest.VocabSize),
		step0Logits:      make([]float32, manifest.VocabSize),
	}
	ok := false
	defer func() {
		if !ok {
			_ = e.Close()
		}
	}()

	e.encBufA = make([]byte, e.encBytes)
	e.encBufB = make([]byte, e.encBytes)
	e.encMask = make([]byte, e.encMaskBytes)
	e.crossKVIn = make([][]byte, 1)
	e.xBufA = make([]byte, e.xDecBytes)
	e.xBufB = make([]byte, e.xDecBytes)
	e.selfMask = make([]byte, e.selfMaskBytes)
	e.finalNormIn = make([][]byte, 1)
	e.finalNormOut = make([][]byte, 1)

	// 1. Load encode phase (encoder_stem + encoder_chunks + cross_kv).
	// On ENOSPC, switch to phase-swapped streaming encode mode cleanly.
	if err := e.loadEncodeChains(); err != nil {
		if errors.Is(err, syscall.ENOSPC) {
			e.phaseSwapped = true
			e.streamEncode = true
			e.allocHeapCrossKVBuffers()
		} else {
			return nil, err
		}
	}

	// 2. If encode loaded eagerly, attempt to also keep decode phase 100% resident.
	// On ENOSPC, fall back to phase-swapped encode/decode while keeping encode ready.
	if e.encodeLoaded {
		if err := e.loadDecodeChains(false); err != nil {
			if errors.Is(err, syscall.ENOSPC) {
				e.phaseSwapped = true
				e.allocHeapCrossKVBuffers()
			} else {
				return nil, err
			}
		}
	}

	ok = true
	return e, nil
}

// Manifest returns the loaded MoonshineManifest.
func (e *MoonshineEngine) Manifest() *MoonshineManifest {
	if e == nil {
		return nil
	}
	return e.manifest
}

// Tokenizer returns the loaded SentencePiece BPE Tokenizer.
func (e *MoonshineEngine) Tokenizer() *tokenizer.Tokenizer {
	if e == nil {
		return nil
	}
	return e.tok
}

// ResidencyMode reports "resident", "phase-swapped", or "stream-encode".
func (e *MoonshineEngine) ResidencyMode() string {
	if e == nil {
		return ""
	}
	if e.streamEncode {
		return "stream-encode"
	}
	if e.phaseSwapped {
		return "phase-swapped"
	}
	return "resident"
}

// Pos returns the current decoder self-KV cache position.
func (e *MoonshineEngine) Pos() int {
	if e == nil {
		return 0
	}
	return e.pos
}

// LastLogits returns the float32 logit vector from the most recent ComputeLogits call.
func (e *MoonshineEngine) LastLogits() []float32 {
	if e == nil {
		return nil
	}
	return e.logits
}

// Step0Logits returns the float32 logit vector immediately after the initial <s> token.
func (e *MoonshineEngine) Step0Logits() []float32 {
	if e == nil {
		return nil
	}
	return e.step0Logits
}

// Reset zeroes all persistent decoder self-KV caches and resets decoder position to 0.
func (e *MoonshineEngine) Reset() {
	if e == nil || e.closed {
		return
	}
	for i := range e.selfKCache {
		if e.selfKCache[i] != nil {
			clear(e.selfKCache[i])
		}
	}
	for i := range e.selfVCache {
		if e.selfVCache[i] != nil {
			clear(e.selfVCache[i])
		}
	}
	e.pos = 0
}

// EncodePCM frames raw 16 kHz mono float32 PCM audio and executes
// encoder_stem -> encoder_chunks -> cross_kv, returning validEncLen in [1, s_enc].
func (e *MoonshineEngine) EncodePCM(samples []float32) (int, error) {
	if e == nil || e.closed {
		return 0, errors.New("engine is closed")
	}

	if !e.encodeLoaded {
		if e.decodeLoaded {
			tSwap := time.Now()
			if err := e.unloadDecodeChains(); err != nil {
				return 0, fmt.Errorf("unload decode phase for encode: %w", err)
			}
			e.phaseSwapDur += time.Since(tSwap)
		}
		if e.streamEncode {
			return e.encodePCMStreaming(samples)
		}
		tSwap := time.Now()
		err := e.loadEncodeChains()
		e.phaseSwapDur += time.Since(tSwap)
		if err != nil {
			if errors.Is(err, syscall.ENOSPC) {
				e.streamEncode = true
				return e.encodePCMStreaming(samples)
			}
			return 0, fmt.Errorf("load encode phase: %w", err)
		}
	}

	tFrame := time.Now()
	validEncLen, err := PackFramedAudioSurface(e.audioFramesSurf, samples, e.manifest)
	e.frameDur = time.Since(tFrame)
	if err != nil {
		return 0, err
	}
	FillEncMask(e.encMask, validEncLen, e.manifest.SEnc, e.maskFP16)

	// 1. encoder_stem
	tStem := time.Now()
	e.encStemOut[0] = e.encBufA
	if _, err := e.encoderStem.StepInto(e.encStemIn, e.encStemOut); err != nil {
		return 0, fmt.Errorf("encoder_stem step: %w", err)
	}
	canonicalizeFP16Bytes(e.encBufA)
	e.encStemDur = time.Since(tStem)

	// 2. encoder_chunks
	tEnc := time.Now()
	curIn, curOut := e.encBufA, e.encBufB
	for ci := range e.encoderChunks {
		ch := &e.encoderChunks[ci]
		ch.inputs[0] = curIn
		ch.inputs[1] = e.encMask
		ch.outputs[0] = curOut
		if _, err := ch.chain.StepInto(ch.inputs, ch.outputs); err != nil {
			return 0, fmt.Errorf("encoder_chunks[%d] step: %w", ci, err)
		}
		canonicalizeFP16Bytes(curOut)
		curIn, curOut = curOut, curIn
	}
	e.encChunksDur = time.Since(tEnc)

	// 3. cross_kv (writes directly into decoder_chunks cross-KV surfaces when resident)
	tXKV := time.Now()
	e.crossKVIn[0] = curIn
	if _, err := e.crossKV.StepInto(e.crossKVIn, e.crossKVOuts); err != nil {
		return 0, fmt.Errorf("cross_kv step: %w", err)
	}
	for _, buf := range e.crossKVOuts {
		canonicalizeFP16Bytes(buf)
	}
	e.crossKVDur = time.Since(tXKV)
	return validEncLen, nil
}

// DecodeLayersStep executes one single-token (W=1) decoder pass at e.pos through all
// decoder_chunks, updates the host self-KV cache, and increments e.pos.
func (e *MoonshineEngine) DecodeLayersStep(tokenID int32) ([]byte, error) {
	if e == nil || e.closed {
		return nil, errors.New("engine is closed")
	}
	if e.pos >= e.manifest.MaxDecLen {
		return nil, fmt.Errorf("decoder step at pos=%d exceeds max_dec_len=%d", e.pos, e.manifest.MaxDecLen)
	}
	if err := e.ensureDecodePhase(); err != nil {
		return nil, err
	}

	tLayers := time.Now()
	pos := e.pos
	maxDecLen := e.manifest.MaxDecLen
	pLen := maxDecLen - 1

	if err := PackDecoderTokenInput(e.xBufA, e.embed, tokenID, e.manifest.DModel); err != nil {
		return nil, err
	}
	FillDecodeMask(e.selfMask, pos, maxDecLen, e.maskFP16)
	cosSurf := e.ropeCos[pos]
	sinSurf := e.ropeSin[pos]

	curIn, curOut := e.xBufA, e.xBufB
	for ci := range e.decoderChunks {
		dc := &e.decoderChunks[ci]
		dc.inputs[0] = curIn
		dc.inputs[1] = cosSurf
		dc.inputs[2] = sinSurf
		dc.inputs[3] = e.selfMask
		dc.inputs[4] = e.encMask
		dc.outputs[0] = curOut
		if _, err := dc.chain.StepInto(dc.inputs, dc.outputs); err != nil {
			return nil, fmt.Errorf("decoder_chunks[%d] step at pos=%d: %w", ci, pos, err)
		}
		canonicalizeFP16Bytes(curOut)
		if pos < pLen {
			for k := 0; k < dc.ref.LayerCount; k++ {
				layer := dc.ref.LayerStart + k
				WriteKVDecodeSlot(e.selfKCache[layer], dc.kNew[k], pos, e.manifest.NumHeads, pLen, e.manifest.HeadDim)
				WriteKVDecodeSlot(e.selfVCache[layer], dc.vNew[k], pos, e.manifest.NumHeads, pLen, e.manifest.HeadDim)
			}
		}
		curIn, curOut = curOut, curIn
	}
	e.decodeLayersDur += time.Since(tLayers)
	e.pos++
	return curIn, nil
}

// ComputeLogits executes final_norm and all lm_head_chunks on decoder hidden state xHidden
// ([1, D, 1, 1]) and returns the full float32 logits vector of length vocab_size.
func (e *MoonshineEngine) ComputeLogits(xHidden []byte) ([]float32, error) {
	if e == nil || e.closed {
		return nil, errors.New("engine is closed")
	}
	if err := e.ensureDecodePhase(); err != nil {
		return nil, err
	}
	tFN := time.Now()
	dst := e.xBufB
	if len(xHidden) > 0 && &xHidden[0] == &e.xBufB[0] {
		dst = e.xBufA
	}
	e.finalNormIn[0] = xHidden
	e.finalNormOut[0] = dst
	if _, err := e.finalNorm.StepInto(e.finalNormIn, e.finalNormOut); err != nil {
		return nil, fmt.Errorf("final_norm_chain step: %w", err)
	}
	canonicalizeFP16Bytes(dst)
	e.finalNormDur += time.Since(tFN)

	tLM := time.Now()
	for ci := range e.lmHeadChunks {
		ch := &e.lmHeadChunks[ci]
		ch.inputs[0] = dst
		if _, err := ch.chain.StepInto(ch.inputs, ch.outs); err != nil {
			return nil, fmt.Errorf("lm_head_chunks[%d] step: %w", ci, err)
		}
		UnpackLMHeadChunk(e.logits, ch.outBuf, ch.ref.VocabStart, ch.ref.VocabCount)
	}
	e.lmHeadDur += time.Since(tLM)
	return e.logits, nil
}

// TranscribeWAV reads a 16-bit PCM WAV file at manifest.SampleRate Hz and transcribes it.
func (e *MoonshineEngine) TranscribeWAV(wavPath string, cfg TranscribeConfig, onToken func(id int32, chunk string)) (*TranscribeResult, error) {
	if e == nil || e.closed {
		return nil, errors.New("engine is closed")
	}
	samples, err := ReadWAVMono(wavPath, e.manifest.SampleRate)
	if err != nil {
		return nil, err
	}
	return e.TranscribePCM(samples, cfg, onToken)
}

// TranscribePCM runs full Moonshine inference (conv1 framing -> encoder_stem ->
// encoder_chunks -> cross_kv -> autoregressive W=1 decoder + final_norm + lm_head)
// on normalized float32 mono PCM audio, streaming decoded UTF-8 chunks via onToken (if non-nil).
func (e *MoonshineEngine) TranscribePCM(samples []float32, cfg TranscribeConfig, onToken func(id int32, chunk string)) (*TranscribeResult, error) {
	if e == nil || e.closed {
		return nil, errors.New("engine is closed")
	}
	e.Reset()
	e.frameDur = 0
	e.encStemDur = 0
	e.encChunksDur = 0
	e.crossKVDur = 0
	e.phaseSwapDur = 0
	e.decodeLayersDur = 0
	e.finalNormDur = 0
	e.lmHeadDur = 0

	tTotal := time.Now()
	validEncLen, err := e.EncodePCM(samples)
	if err != nil {
		return nil, err
	}
	if err := e.ensureDecodePhase(); err != nil {
		return nil, err
	}

	tDecode := time.Now()
	lastHidden, err := e.DecodeLayersStep(e.manifest.DecoderStartTokenID)
	if err != nil {
		return nil, err
	}
	decodeSteps := 1
	logits, err := e.ComputeLogits(lastHidden)
	if err != nil {
		return nil, err
	}
	copy(e.step0Logits, logits)

	rem := e.manifest.MaxDecLen - 1
	maxTokens := cfg.MaxTokens
	if maxTokens <= 0 || maxTokens > rem {
		maxTokens = rem
	}

	sd := e.tok.NewStreamDecoder(true)
	var textBuf strings.Builder
	var generated []int32
	stopReason := "max_tokens"

	for step := 0; step < maxTokens; step++ {
		nextTok, err := GreedyArgmax(logits)
		if err != nil {
			return nil, fmt.Errorf("select token at step %d: %w", step, err)
		}
		if nextTok == e.manifest.EOSID {
			stopReason = "eos"
			break
		}
		generated = append(generated, nextTok)
		chunk := sd.Push(nextTok)
		if chunk != "" {
			textBuf.WriteString(chunk)
			if onToken != nil {
				onToken(nextTok, chunk)
			}
		}
		if step+1 >= maxTokens {
			if 1+len(generated) >= e.manifest.MaxDecLen {
				stopReason = "ctx_limit"
			} else {
				stopReason = "max_tokens"
			}
			break
		}
		hidden, err := e.DecodeLayersStep(nextTok)
		if err != nil {
			return nil, err
		}
		decodeSteps++
		logits, err = e.ComputeLogits(hidden)
		if err != nil {
			return nil, err
		}
	}

	if tail := sd.Flush(); tail != "" {
		textBuf.WriteString(tail)
		if onToken != nil {
			onToken(-1, tail)
		}
	}

	decodeDur := time.Since(tDecode)
	totalDur := time.Since(tTotal)

	decodeMS := float64(decodeDur.Nanoseconds()) / 1e6
	totalMS := float64(totalDur.Nanoseconds()) / 1e6
	totalS := totalDur.Seconds()

	nAudio := len(samples)
	if nAudio > e.manifest.MaxSamples {
		nAudio = e.manifest.MaxSamples
	}
	audioDurS := float64(nAudio) / float64(e.manifest.SampleRate)

	var decodeTokS, decodeMSPerTok float64
	if decodeSteps > 0 && decodeDur > 0 {
		decodeTokS = float64(decodeSteps) / decodeDur.Seconds()
		decodeMSPerTok = decodeMS / float64(decodeSteps)
	}

	var rtf, realtimeFactor float64
	if totalS > 0 && audioDurS > 0 {
		rtf = totalS / audioDurS
		realtimeFactor = audioDurS / totalS
	}

	return &TranscribeResult{
		Text:            textBuf.String(),
		GeneratedTokens: generated,
		StopReason:      stopReason,
		ResidencyMode:   e.ResidencyMode(),
		AudioDurationS:  audioDurS,
		ValidEncLen:     validEncLen,
		SEnc:            e.manifest.SEnc,
		FrameMS:         float64(e.frameDur.Nanoseconds()) / 1e6,
		EncoderStemMS:   float64(e.encStemDur.Nanoseconds()) / 1e6,
		EncoderMS:       float64(e.encChunksDur.Nanoseconds()) / 1e6,
		CrossKVMS:       float64(e.crossKVDur.Nanoseconds()) / 1e6,
		PhaseSwapMS:     float64(e.phaseSwapDur.Nanoseconds()) / 1e6,
		DecodeMS:        decodeMS,
		DecodeLayersMS:  float64(e.decodeLayersDur.Nanoseconds()) / 1e6,
		FinalNormMS:     float64(e.finalNormDur.Nanoseconds()) / 1e6,
		LMHeadMS:        float64(e.lmHeadDur.Nanoseconds()) / 1e6,
		TotalMS:         totalMS,
		DecodeSteps:     decodeSteps,
		GeneratedCount:  len(generated),
		DecodeTokS:      decodeTokS,
		DecodeMSPerTok:  decodeMSPerTok,
		RTF:             rtf,
		RealtimeFactor:  realtimeFactor,
	}, nil
}
