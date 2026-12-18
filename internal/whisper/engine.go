package whisper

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

// EngineOptions configures device selection and surface execution mode for WhisperEngine.
type EngineOptions struct {
	Device  string
	InPlace bool
}

// TranscribeConfig configures Whisper prompt tokens, decoding limits, and token suppression.
type TranscribeConfig struct {
	Lang         string
	Task         string
	Timestamps   bool
	MaxTokens    int
	NoSuppress   bool
	PromptTokens []int32
}

// TranscribeResult summarizes one full Whisper transcription run.
type TranscribeResult struct {
	Text            string  `json:"text"`
	PromptTokens    []int32 `json:"prompt_tokens"`
	GeneratedTokens []int32 `json:"generated_tokens"`
	StopReason      string  `json:"stop_reason"`
	AudioDurationS  float64 `json:"audio_duration_s,omitempty"`
	MelMS           float64 `json:"mel_ms,omitempty"`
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
	Speedup30s      float64 `json:"speedup_30s"`
	AudioSpeedup    float64 `json:"audio_speedup,omitempty"`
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

// WhisperEngine executes end-to-end Whisper speech recognition using persistent ANE
// PreparedChains for encoder_stem, encoder_chunks, cross_kv, decoder_chunks, final_norm,
// and lm_head_chunks. When a model's combined encoder+decoder stage count exceeds the
// hardware's simultaneous loaded-program limit (ENOSPC on LOAD), WhisperEngine
// automatically switches to phase-swapped encode/decode (and on-demand encoder streaming
// when the encoder alone exceeds the limit), keeping the entire decoder phase 100%
// resident with zero per-token swapping.
type WhisperEngine struct {
	tr       ane.Transport
	prepOpts ane.ChainPrepareOptions
	manifest *WhisperManifest
	genCfg   *GenerationConfig
	tok      *tokenizer.Tokenizer

	embed       []byte // [vocab_size, d_model] raw FP16
	decPosEmbed []byte // [max_target_positions, d_model] raw FP16
	encPosRaw   []byte // [1, d_model, max_source_positions] raw FP16
	maskFP16    uint16

	// Precomputed surface byte sizes.
	melBytes         int
	encBytes         int
	xDecBytes        int
	maskBytes        int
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
	melSurf      []byte
	encPosSurf   []byte
	encStemIn    [][]byte
	encStemOut   [][]byte
	encBufA      []byte
	encBufB      []byte
	crossKVIn    [][]byte
	crossKVOuts  [][]byte // length 2*decoder_layers: [k_enc_0, v_enc_0, ...]
	encStemDur   time.Duration
	encChunksDur time.Duration
	crossKVDur   time.Duration
	phaseSwapDur time.Duration

	// Persistent decoder self-KV caches [decoder_layers], each [1, H, max_target_positions-1, head_dim].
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

// PackMelSurface packs a [numMelBins, nFrames] row-major float32 log-Mel spectrogram into
// a [1, numMelBins, 1, nFrames] FP16 ANE surface, canonicalizing -0.0 (0x8000) to +0.0.
func PackMelSurface(dst []byte, mel []float32, numMelBins, nFrames int) error {
	wantElems := numMelBins * nFrames
	if len(mel) != wantElems {
		return fmt.Errorf("mel spectrogram length %d != expected %d (%dx%d)", len(mel), wantElems, numMelBins, nFrames)
	}
	wantDst := SurfSpan(numMelBins, 1, nFrames)
	if len(dst) != wantDst {
		return fmt.Errorf("mel surface size %d != expected %d", len(dst), wantDst)
	}
	rowStride := SurfRow(nFrames)
	clear(dst)
	for m := 0; m < numMelBins; m++ {
		srcBase := m * nFrames
		dstBase := m * rowStride
		for t := 0; t < nFrames; t++ {
			u := canonicalizeFP16(fp16.FromFloat32(mel[srcBase+t]))
			binary.LittleEndian.PutUint16(dst[dstBase+2*t:], u)
		}
	}
	return nil
}

// PackEncPosEmbed packs contiguous [1, dModel, maxSourcePositions] raw FP16 positional
// embeddings into a 64B-row-aligned [1, dModel, 1, maxSourcePositions] ANE surface,
// canonicalizing -0.0 to +0.0.
func PackEncPosEmbed(dst []byte, raw []byte, dModel, maxSourcePositions int) error {
	wantRaw := dModel * maxSourcePositions * 2
	if len(raw) != wantRaw {
		return fmt.Errorf("enc_pos_embed size %d != expected %d", len(raw), wantRaw)
	}
	wantDst := SurfSpan(dModel, 1, maxSourcePositions)
	if len(dst) != wantDst {
		return fmt.Errorf("enc_pos_embed surface size %d != expected %d", len(dst), wantDst)
	}
	rowBytes := maxSourcePositions * 2
	rowStride := SurfRow(maxSourcePositions)
	clear(dst)
	for d := 0; d < dModel; d++ {
		srcOff := d * rowBytes
		dstOff := d * rowStride
		copy(dst[dstOff:dstOff+rowBytes], raw[srcOff:srcOff+rowBytes])
		canonicalizeFP16Bytes(dst[dstOff : dstOff+rowBytes])
	}
	return nil
}

// PackDecoderTokenInput computes FP16(embed[tokenID] + decPosEmbed[pos]) and packs it into
// a [1, dModel, 1, 1] ANE surface, canonicalizing -0.0 (0x8000) to +0.0.
func PackDecoderTokenInput(dst []byte, embed, decPosEmbed []byte, tokenID int32, pos, dModel int) error {
	if tokenID < 0 {
		return fmt.Errorf("token id %d out of range", tokenID)
	}
	if pos < 0 {
		return fmt.Errorf("decoder position %d out of range", pos)
	}
	rowBytes := dModel * 2
	tokOff := int(tokenID) * rowBytes
	if tokOff+rowBytes > len(embed) {
		return fmt.Errorf("token id %d exceeds embedding table (%d bytes)", tokenID, len(embed))
	}
	posOff := pos * rowBytes
	if posOff+rowBytes > len(decPosEmbed) {
		return fmt.Errorf("decoder position %d exceeds dec_pos_embed (%d bytes)", pos, len(decPosEmbed))
	}
	wantDst := SurfSpan(dModel, 1, 1)
	if len(dst) != wantDst {
		return fmt.Errorf("decoder x surface size %d != expected %d", len(dst), wantDst)
	}
	clear(dst)
	for d := 0; d < dModel; d++ {
		eU := binary.LittleEndian.Uint16(embed[tokOff+2*d:])
		pU := binary.LittleEndian.Uint16(decPosEmbed[posOff+2*d:])
		sum := fp16.ToFloat32(eU) + fp16.ToFloat32(pU)
		u := canonicalizeFP16(fp16.FromFloat32(sum))
		binary.LittleEndian.PutUint16(dst[d*RowAlignBytes:], u)
	}
	return nil
}

// FillDecodeMask builds the [1, 1, 1, ctxLen] causal attention mask for decode position pos:
// 0.0 at [0..pos-1] and ctxLen-1, maskFP16 at [pos..ctxLen-2].
func FillDecodeMask(dst []byte, pos, ctxLen int, maskFP16 uint16) {
	maskFP16 = canonicalizeFP16(maskFP16)
	clear(dst)
	for col := pos; col < ctxLen-1; col++ {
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

// ApplySuppressions sets suppressed token logits to -Inf.
func ApplySuppressions(logits []float32, suppress []int32) {
	negInf := float32(math.Inf(-1))
	n := len(logits)
	for _, id := range suppress {
		if id >= 0 && int(id) < n {
			logits[id] = negInf
		}
	}
}

// GreedyArgmax returns the lowest index with the maximum unsuppressed non-NaN logit value.
// Returns an error if logits is empty or every entry is NaN or -Inf (suppressed).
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
		return 0, errors.New("no valid unsuppressed logit available")
	}
	return bestID, nil
}

// ErrNoMatchingDevice is returned when no compatible Linux accel/ane device is available.
var ErrNoMatchingDevice = ane.ErrNoMatchingDevice

// Open loads a Whisper model bundle using the Linux accel/ane transport.
func Open(modelPath string, opts EngineOptions) (*WhisperEngine, error) {
	return OpenWhisperEngine(ane.LinuxTransport{}, modelPath, opts)
}

// OpenWhisperEngine loads a Whisper model directory, validates all weights and chain
// surface geometries, prepares persistent ANE chains atomically (with full LIFO rollback
// on error), and automatically enters phase-swapped encode/decode mode if the combined
// encoder+decoder stage count exceeds the ANE loaded-program aperture (ENOSPC).
func OpenWhisperEngine(tr ane.Transport, modelPath string, opts EngineOptions) (*WhisperEngine, error) {
	if tr == nil {
		return nil, errors.New("nil ane.Transport")
	}
	manifest, err := LoadWhisperManifest(modelPath)
	if err != nil {
		return nil, err
	}
	genCfg, err := LoadOptionalGenerationConfig(manifest)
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

	decPosPath := manifest.ResolvePath(manifest.DecPosEmbedPath)
	decPosEmbed, err := os.ReadFile(decPosPath)
	if err != nil {
		return nil, fmt.Errorf("read dec_pos_embed %q: %w", decPosPath, err)
	}
	wantDecPosBytes := manifest.MaxTargetPositions * manifest.DModel * 2
	if len(decPosEmbed) != wantDecPosBytes {
		return nil, fmt.Errorf("dec_pos_embed %q size %d != expected %d", decPosPath, len(decPosEmbed), wantDecPosBytes)
	}
	canonicalizeFP16Bytes(decPosEmbed)

	encPosPath := manifest.ResolvePath(manifest.EncPosEmbedPath)
	encPosRaw, err := os.ReadFile(encPosPath)
	if err != nil {
		return nil, fmt.Errorf("read enc_pos_embed %q: %w", encPosPath, err)
	}
	wantEncPosRaw := manifest.DModel * manifest.MaxSourcePositions * 2
	if len(encPosRaw) != wantEncPosRaw {
		return nil, fmt.Errorf("enc_pos_embed %q size %d != expected %d", encPosPath, len(encPosRaw), wantEncPosRaw)
	}

	dModel := manifest.DModel
	sLen := manifest.MaxSourcePositions
	wMel := 2 * sLen
	ctxLen := manifest.MaxTargetPositions
	hDec := manifest.DecoderAttentionHeads
	headDim := manifest.HeadDim

	e := &WhisperEngine{
		tr:               tr,
		prepOpts:         ane.ChainPrepareOptions{Device: opts.Device, InPlace: opts.InPlace},
		manifest:         manifest,
		genCfg:           genCfg,
		tok:              tok,
		embed:            embed,
		decPosEmbed:      decPosEmbed,
		encPosRaw:        encPosRaw,
		maskFP16:         canonicalizeFP16(fp16.FromFloat32(manifest.EffectiveMaskValue())),
		melBytes:         SurfSpan(manifest.NumMelBins, 1, wMel),
		encBytes:         SurfSpan(dModel, 1, sLen),
		xDecBytes:        SurfSpan(dModel, 1, 1),
		maskBytes:        SurfRow(ctxLen),
		selfKVCacheBytes: SurfSpan(hDec, ctxLen-1, headDim),
		selfKVNewBytes:   SurfSpan(hDec, 1, headDim),
		crossKBytes:      SurfSpan(hDec, headDim, sLen),
		crossVBytes:      SurfSpan(hDec, sLen, headDim),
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
	e.crossKVIn = make([][]byte, 1)
	e.xBufA = make([]byte, e.xDecBytes)
	e.xBufB = make([]byte, e.xDecBytes)
	e.selfMask = make([]byte, e.maskBytes)
	e.finalNormIn = make([][]byte, 1)
	e.finalNormOut = make([][]byte, 1)

	// 1. Load encode phase first (encoder_stem + encoder_chunks + cross_kv) so the first
	// utterance can start encoding immediately without unloading decode.
	// On ENOSPC, the encoder alone exceeds the hardware program slot limit -> enable
	// phase-swapped streaming encode mode right away.
	if err := e.loadEncodeChains(); err != nil {
		if errors.Is(err, syscall.ENOSPC) {
			e.phaseSwapped = true
			e.streamEncode = true
			e.allocHeapCrossKVBuffers()
		} else {
			return nil, err
		}
	}

	// 2. If encode loaded eagerly, try to also load decode phase (decoder_chunks +
	// final_norm + lm_head_chunks) so both phases stay resident with zero swapping.
	// On ENOSPC, drop decode into phase-swapped mode while keeping encode ready.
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

// Manifest returns the loaded WhisperManifest.
func (e *WhisperEngine) Manifest() *WhisperManifest {
	if e == nil {
		return nil
	}
	return e.manifest
}

// GenerationConfig returns the loaded optional GenerationConfig (may be nil).
func (e *WhisperEngine) GenerationConfig() *GenerationConfig {
	if e == nil {
		return nil
	}
	return e.genCfg
}

// Tokenizer returns the loaded Tokenizer.
func (e *WhisperEngine) Tokenizer() *tokenizer.Tokenizer {
	if e == nil {
		return nil
	}
	return e.tok
}

// Pos returns the current decoder self-KV cache position.
func (e *WhisperEngine) Pos() int {
	if e == nil {
		return 0
	}
	return e.pos
}

// LastLogits returns the float32 logit vector from the most recent ComputeLogits call.
func (e *WhisperEngine) LastLogits() []float32 {
	if e == nil {
		return nil
	}
	return e.logits
}

// Step0Logits returns the float32 logit vector immediately after the initial decoder prompt
// (before token suppression), useful for exact logit cosine comparison against FP32 references.
func (e *WhisperEngine) Step0Logits() []float32 {
	if e == nil {
		return nil
	}
	return e.step0Logits
}

// Reset zeroes all persistent decoder self-KV caches and resets decoder position to 0.
func (e *WhisperEngine) Reset() {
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

// unwrapSpecialToken strips symmetric "<|" and "|>" delimiters from a lowercased,
// trimmed token string. Unbalanced delimiters (e.g. "<|en", "en|>") or empty
// bracketed tokens ("<|>", "<||>") return an error.
func unwrapSpecialToken(norm string) (string, error) {
	hasPrefix := strings.HasPrefix(norm, "<|")
	hasSuffix := strings.HasSuffix(norm, "|>")
	if hasPrefix != hasSuffix {
		return "", fmt.Errorf("unbalanced whisper token brackets %q", norm)
	}
	inner := norm
	if hasPrefix {
		if len(norm) <= 4 {
			return "", fmt.Errorf("empty whisper special token %q", norm)
		}
		inner = norm[2 : len(norm)-2]
	}
	if strings.Contains(inner, "<|") || strings.Contains(inner, "|>") {
		return "", fmt.Errorf("malformed whisper token brackets %q", norm)
	}
	return inner, nil
}

// BuildDefaultPromptTokens constructs the Whisper initial decoder prompt token IDs
// for the given language, task ("transcribe" or "translate"), and timestamps flag.
func (e *WhisperEngine) BuildDefaultPromptTokens(lang, task string, timestamps bool) ([]int32, error) {
	if e == nil || e.closed {
		return nil, errors.New("engine is closed")
	}
	prompt := []int32{e.manifest.DecoderStartTokenID}

	multilingual := true
	if e.genCfg != nil && e.genCfg.IsMultilingual != nil {
		multilingual = *e.genCfg.IsMultilingual
	}

	if multilingual {
		langNorm := strings.ToLower(strings.TrimSpace(lang))
		if langNorm == "" {
			langNorm = "en"
		}
		langKey, err := unwrapSpecialToken(langNorm)
		if err != nil {
			return nil, fmt.Errorf("invalid whisper language %q: %w", lang, err)
		}
		langTok := "<|" + langKey + "|>"
		var langID int32
		var foundLang bool
		if e.genCfg != nil && len(e.genCfg.LangToID) > 0 {
			langID, foundLang = e.genCfg.LangToID[langTok]
		} else {
			langID, foundLang = e.tok.TokenToID(langTok)
		}
		if !foundLang {
			return nil, fmt.Errorf("unknown whisper language token %q", langTok)
		}
		prompt = append(prompt, langID)

		taskNorm := strings.ToLower(strings.TrimSpace(task))
		if taskNorm == "" {
			taskNorm = "transcribe"
		}
		taskKey, err := unwrapSpecialToken(taskNorm)
		if err != nil {
			return nil, fmt.Errorf("invalid whisper task %q: %w", task, err)
		}
		var taskID int32
		var foundTask bool
		if e.genCfg != nil && len(e.genCfg.TaskToID) > 0 {
			taskID, foundTask = e.genCfg.TaskToID[taskKey]
		}
		if !foundTask && (taskKey == "transcribe" || taskKey == "translate") {
			taskID, foundTask = e.tok.TokenToID("<|" + taskKey + "|>")
		}
		if !foundTask {
			return nil, fmt.Errorf("unknown whisper task %q (expected \"transcribe\" or \"translate\")", task)
		}
		prompt = append(prompt, taskID)
	}

	if !timestamps {
		if e.genCfg != nil && e.genCfg.NoTimestampsTokenID != nil {
			prompt = append(prompt, *e.genCfg.NoTimestampsTokenID)
		} else if id, ok := e.tok.TokenToID("<|notimestamps|>"); ok {
			prompt = append(prompt, id)
		}
	}

	return prompt, nil
}

// EncodeMel executes encoder_stem -> encoder_chunks -> cross_kv on a [num_mel_bins, 2*S]
// row-major float32 log-Mel spectrogram, populating the decoder cross-KV surfaces.
func (e *WhisperEngine) EncodeMel(mel []float32) error {
	if e == nil || e.closed {
		return errors.New("engine is closed")
	}
	wMel := 2 * e.manifest.MaxSourcePositions
	if len(mel) != e.manifest.NumMelBins*wMel {
		return fmt.Errorf("mel spectrogram length %d != expected %d (%dx%d)",
			len(mel), e.manifest.NumMelBins*wMel, e.manifest.NumMelBins, wMel)
	}

	if !e.encodeLoaded {
		if e.decodeLoaded {
			tSwap := time.Now()
			if err := e.unloadDecodeChains(); err != nil {
				return fmt.Errorf("unload decode phase for encode: %w", err)
			}
			e.phaseSwapDur += time.Since(tSwap)
		}
		if e.streamEncode {
			return e.encodeMelStreaming(mel)
		}
		tSwap := time.Now()
		err := e.loadEncodeChains()
		e.phaseSwapDur += time.Since(tSwap)
		if err != nil {
			if errors.Is(err, syscall.ENOSPC) {
				e.streamEncode = true
				return e.encodeMelStreaming(mel)
			}
			return fmt.Errorf("load encode phase: %w", err)
		}
	}

	if err := PackMelSurface(e.melSurf, mel, e.manifest.NumMelBins, wMel); err != nil {
		return err
	}

	// 1. encoder_stem
	tStem := time.Now()
	e.encStemOut[0] = e.encBufA
	if _, err := e.encoderStem.StepInto(e.encStemIn, e.encStemOut); err != nil {
		return fmt.Errorf("encoder_stem step: %w", err)
	}
	canonicalizeFP16Bytes(e.encBufA)
	e.encStemDur = time.Since(tStem)

	// 2. encoder_chunks
	tEnc := time.Now()
	curIn, curOut := e.encBufA, e.encBufB
	for ci := range e.encoderChunks {
		ch := &e.encoderChunks[ci]
		ch.inputs[0] = curIn
		ch.outputs[0] = curOut
		if _, err := ch.chain.StepInto(ch.inputs, ch.outputs); err != nil {
			return fmt.Errorf("encoder_chunks[%d] step: %w", ci, err)
		}
		canonicalizeFP16Bytes(curOut)
		curIn, curOut = curOut, curIn
	}
	e.encChunksDur = time.Since(tEnc)

	// 3. cross_kv (writes directly into decoder_chunks cross-KV surfaces when all chains are resident)
	tXKV := time.Now()
	e.crossKVIn[0] = curIn
	if _, err := e.crossKV.StepInto(e.crossKVIn, e.crossKVOuts); err != nil {
		return fmt.Errorf("cross_kv step: %w", err)
	}
	for _, buf := range e.crossKVOuts {
		canonicalizeFP16Bytes(buf)
	}
	e.crossKVDur = time.Since(tXKV)
	return nil
}

// DecodeLayersStep executes one single-token (W=1) decoder pass at e.pos through all
// decoder_chunks, writes the new self-KV slot into selfKCache/selfVCache, and increments e.pos.
func (e *WhisperEngine) DecodeLayersStep(tokenID int32) ([]byte, error) {
	if e == nil || e.closed {
		return nil, errors.New("engine is closed")
	}
	if e.pos >= e.manifest.MaxTargetPositions {
		return nil, fmt.Errorf("decoder step at pos=%d exceeds max_target_positions=%d", e.pos, e.manifest.MaxTargetPositions)
	}
	if err := e.ensureDecodePhase(); err != nil {
		return nil, err
	}

	tLayers := time.Now()
	pos := e.pos
	ctxLen := e.manifest.MaxTargetPositions
	pLen := ctxLen - 1

	if err := PackDecoderTokenInput(e.xBufA, e.embed, e.decPosEmbed, tokenID, pos, e.manifest.DModel); err != nil {
		return nil, err
	}
	FillDecodeMask(e.selfMask, pos, ctxLen, e.maskFP16)

	curIn, curOut := e.xBufA, e.xBufB
	for ci := range e.decoderChunks {
		dc := &e.decoderChunks[ci]
		dc.inputs[0] = curIn
		dc.outputs[0] = curOut
		if _, err := dc.chain.StepInto(dc.inputs, dc.outputs); err != nil {
			return nil, fmt.Errorf("decoder_chunks[%d] step at pos=%d: %w", ci, pos, err)
		}
		canonicalizeFP16Bytes(curOut)
		if pos < pLen {
			for k := 0; k < dc.ref.LayerCount; k++ {
				layer := dc.ref.LayerStart + k
				WriteKVDecodeSlot(e.selfKCache[layer], dc.kNew[k], pos, e.manifest.DecoderAttentionHeads, pLen, e.manifest.HeadDim)
				WriteKVDecodeSlot(e.selfVCache[layer], dc.vNew[k], pos, e.manifest.DecoderAttentionHeads, pLen, e.manifest.HeadDim)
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
func (e *WhisperEngine) ComputeLogits(xHidden []byte) ([]float32, error) {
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

// TranscribeMel runs full Whisper inference (encoder_stem -> encoder_chunks -> cross_kv ->
// autoregressive W=1 decoder + final_norm + lm_head) on a log-Mel spectrogram, streaming
// decoded UTF-8 text chunks via onToken (if non-nil).
func (e *WhisperEngine) TranscribeMel(mel []float32, cfg TranscribeConfig, onToken func(id int32, chunk string)) (*TranscribeResult, error) {
	if e == nil || e.closed {
		return nil, errors.New("engine is closed")
	}
	e.Reset()
	e.encStemDur = 0
	e.encChunksDur = 0
	e.crossKVDur = 0
	e.phaseSwapDur = 0
	e.decodeLayersDur = 0
	e.finalNormDur = 0
	e.lmHeadDur = 0

	var promptTokens []int32
	if len(cfg.PromptTokens) > 0 {
		promptTokens = append([]int32(nil), cfg.PromptTokens...)
	} else {
		var err error
		promptTokens, err = e.BuildDefaultPromptTokens(cfg.Lang, cfg.Task, cfg.Timestamps)
		if err != nil {
			return nil, err
		}
	}
	if len(promptTokens) == 0 {
		return nil, errors.New("decoder prompt must contain at least 1 token")
	}
	if len(promptTokens) > e.manifest.MaxTargetPositions {
		return nil, fmt.Errorf("decoder prompt length %d exceeds max_target_positions=%d", len(promptTokens), e.manifest.MaxTargetPositions)
	}
	for i, id := range promptTokens {
		if id < 0 || int(id) >= e.manifest.VocabSize {
			return nil, fmt.Errorf("prompt token[%d] id %d out of range [0, %d)", i, id, e.manifest.VocabSize)
		}
	}

	tTotal := time.Now()
	if err := e.EncodeMel(mel); err != nil {
		return nil, err
	}
	if err := e.ensureDecodePhase(); err != nil {
		return nil, err
	}

	tDecode := time.Now()
	decodeSteps := 0
	var lastHidden []byte
	for _, tokID := range promptTokens {
		var err error
		lastHidden, err = e.DecodeLayersStep(tokID)
		if err != nil {
			return nil, err
		}
		decodeSteps++
	}
	logits, err := e.ComputeLogits(lastHidden)
	if err != nil {
		return nil, err
	}
	// Preserve raw step-0 logits before any suppression for verification / dumping.
	copy(e.step0Logits, logits)

	rem := e.manifest.MaxTargetPositions - len(promptTokens)
	maxTokens := cfg.MaxTokens
	if maxTokens <= 0 || maxTokens > rem {
		maxTokens = rem
	}

	skipSpecial := !cfg.Timestamps
	sd := e.tok.NewStreamDecoder(skipSpecial)
	var textBuf strings.Builder
	var generated []int32
	stopReason := "max_tokens"
	if rem <= 0 {
		stopReason = "ctx_limit"
	}

	for step := 0; step < maxTokens; step++ {
		if !cfg.NoSuppress && e.genCfg != nil {
			ApplySuppressions(logits, e.genCfg.SuppressTokens)
			if step == 0 {
				ApplySuppressions(logits, e.genCfg.BeginSuppressTokens)
			}
		}
		nextTok, err := GreedyArgmax(logits)
		if err != nil {
			return nil, fmt.Errorf("select token at step %d: %w", step, err)
		}
		if nextTok == e.manifest.EOSTokenID {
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
		if step+1 >= maxTokens || e.pos >= e.manifest.MaxTargetPositions {
			if len(promptTokens)+len(generated) >= e.manifest.MaxTargetPositions {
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

	var decodeTokS, decodeMSPerTok float64
	if decodeSteps > 0 && decodeDur > 0 {
		decodeTokS = float64(decodeSteps) / decodeDur.Seconds()
		decodeMSPerTok = decodeMS / float64(decodeSteps)
	}

	var rtf, speedup30s float64
	if totalS > 0 {
		rtf = totalS / float64(WhisperChunkSecs)
		speedup30s = float64(WhisperChunkSecs) / totalS
	}

	return &TranscribeResult{
		Text:            textBuf.String(),
		PromptTokens:    promptTokens,
		GeneratedTokens: generated,
		StopReason:      stopReason,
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
		Speedup30s:      speedup30s,
	}, nil
}

// TranscribeSamples computes the Whisper log-Mel spectrogram from 16 kHz mono float32
// samples ([-1, 1]) and transcribes it, filling MelMS and audio speedup fields.
func (e *WhisperEngine) TranscribeSamples(
	samples []float32,
	cfg TranscribeConfig,
	onToken func(id int32, chunk string),
) (*TranscribeResult, error) {
	if e == nil || e.closed {
		return nil, errors.New("engine is closed")
	}
	tMel := time.Now()
	mel, err := ComputeWhisperLogMel(samples, e.manifest.NumMelBins)
	if err != nil {
		return nil, fmt.Errorf("compute log-mel: %w", err)
	}
	melDur := time.Since(tMel)

	res, err := e.TranscribeMel(mel, cfg, onToken)
	if err != nil {
		return nil, err
	}
	res.MelMS = float64(melDur.Nanoseconds()) / 1e6
	res.TotalMS += res.MelMS
	totalS := res.TotalMS / 1000.0
	audioDurS := float64(len(samples)) / float64(WhisperSampleRate)
	if totalS > 0 {
		res.RTF = totalS / float64(WhisperChunkSecs)
		res.Speedup30s = float64(WhisperChunkSecs) / totalS
		if audioDurS > 0 {
			res.AudioDurationS = audioDurS
			res.AudioSpeedup = audioDurS / totalS
		}
	}
	return res, nil
}

// TranscribeWAV loads a 16-bit PCM 16 kHz RIFF/WAVE file and transcribes it.
func (e *WhisperEngine) TranscribeWAV(
	wavPath string,
	cfg TranscribeConfig,
	onToken func(id int32, chunk string),
) (*TranscribeResult, error) {
	if e == nil || e.closed {
		return nil, errors.New("engine is closed")
	}
	samples, err := ReadWAV16kMono(wavPath)
	if err != nil {
		return nil, err
	}
	return e.TranscribeSamples(samples, cfg, onToken)
}
