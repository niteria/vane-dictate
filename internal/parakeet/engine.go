package parakeet

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"strings"
	"syscall"
	"time"

	"github.com/aurora-silicon/vane/pkg/ane"
	"github.com/aurora-silicon/vane/pkg/fp16"
)

const spMetaspace = "\u2581"

// EngineOptions configures device selection and surface execution mode for ParakeetEngine.
type EngineOptions struct {
	Device  string
	InPlace bool
}

// TranscribeConfig configures TDT greedy decoding options.
type TranscribeConfig struct {
	MaxSymbols int // max emitted non-blank symbols per encoder frame on dur==0 (<=0 uses manifest.MaxSymbols)
}

// TranscribeResult summarizes one full Parakeet-TDT speech transcription run.
type TranscribeResult struct {
	Text            string  `json:"text"`
	GeneratedTokens []int32 `json:"generated_tokens"`
	ResidencyMode   string  `json:"residency_mode"`
	AudioDurationS  float64 `json:"audio_duration_s"`
	BucketDurationS float64 `json:"bucket_duration_s"`
	ValidMelLen     int     `json:"valid_mel_len"`
	TMel            int     `json:"t_mel"`
	ValidEncLen     int     `json:"valid_enc_len"`
	TEnc            int     `json:"t_enc"`
	MelMS           float64 `json:"mel_ms"`
	EncoderStemMS   float64 `json:"encoder_stem_ms"`
	EncoderMS       float64 `json:"encoder_ms"`
	PhaseSwapMS     float64 `json:"phase_swap_ms,omitempty"`
	DecodeMS        float64 `json:"decode_ms"`
	PredStepMS      float64 `json:"pred_step_ms"`
	JointStepMS     float64 `json:"joint_step_ms"`
	TotalMS         float64 `json:"total_ms"`
	JointSteps      int     `json:"joint_steps"`
	PredSteps       int     `json:"pred_steps"`
	GeneratedCount  int     `json:"generated_count"`
	DecodeTokS      float64 `json:"decode_tok_s"`
	DecodeMSPerTok  float64 `json:"decode_ms_per_tok"`
	RTF             float64 `json:"rtf"`
	RealtimeFactor  float64 `json:"realtime_factor"`
	BucketRTF       float64 `json:"bucket_rtf"`
	BucketSpeedup   float64 `json:"bucket_speedup"`
}

type encoderChunkRuntime struct {
	ref     EncoderChunkRef
	chain   *ane.PreparedChain
	inputs  [][]byte
	outputs [][]byte
}

// ParakeetEngine executes end-to-end NVIDIA Parakeet-TDT FastConformer speech recognition
// using persistent ANE PreparedChains for enc_stem, encoder_chunks (with final fused
// joint.enc projection), pred_step (5-in/5-out 2-layer LSTM + joint.pred), and joint_step.
// When simultaneous residency exceeds the hardware loaded-program aperture (ENOSPC),
// ParakeetEngine transparently falls back to phase-swapped encode/decode or 1-chain-at-a-time
// streaming encode while keeping the 2-stage TDT decoder 100% resident with 0 per-token swaps.
type ParakeetEngine struct {
	tr       ane.Transport
	prepOpts ane.ChainPrepareOptions
	manifest *ParakeetManifest
	vocab    []string

	embed    []byte // [vocab_size+1, pred_hidden] raw FP16 (-0.0 canonicalized, blank row zeroed)
	maskFP16 uint16
	melPlan  *MelPlan

	// Precomputed ANE surface byte sizes.
	melBytes      int
	encBytes      int
	encProjBytes  int
	encMaskBytes  int
	convMaskBytes int
	stateBytes    int
	predBytes     int
	logitsBytes   int

	// Phase 1 (encode) chains.
	encStem         *ane.PreparedChain
	encoderChunks   []encoderChunkRuntime
	encodeLoaded    bool
	extEncodeActive bool
	extEncPing      *ane.ExternalSurface
	extEncPong      *ane.ExternalSurface
	extEncMasks     *ane.ExternalSurface // packed (enc_mask, conv_mask) when extEncMaskPacked
	extEncMask      *ane.ExternalSurface // standalone enc_mask when !extEncMaskPacked
	extConvMask     *ane.ExternalSurface // standalone conv_mask when !extEncMaskPacked
	extEncProj      *ane.ExternalSurface
	extEncMaskPack  bool
	extEncMaskOff   int
	extConvMaskOff  int

	// Phase 2 (decode) chains (100% resident during TDT greedy decoding).
	predStep         *ane.PreparedChain
	jointStep        *ane.PreparedChain
	decodeLoaded     bool
	extDecodeActive  bool
	extPredPacked    *ane.ExternalSurface
	extPredOut       *ane.ExternalSurface
	extPredStateOffs [4]int // byte offsets of h0_out, c0_out, h1_out, c1_out inside extPredOut
	extPredInOffs    [3]int // byte offsets of c0, h1, c1 inside extPredPacked
	jointDirectExec  bool
	jointLogitsView  []byte

	// Dynamic residency flags triggered automatically on ENOSPC.
	phaseSwapped bool
	streamEncode bool

	// Encoder reusable buffers.
	melSurf       []byte
	encStemIn     [][]byte
	encStemOut    [][]byte
	encBufA       []byte
	encBufB       []byte
	encProjBuf    []byte // [1, joint_hidden, 1, t_enc] fallback heap buffer
	activeEncProj []byte // points to extEncProj.Bytes() in resident ext mode, else encProjBuf
	encMask       []byte
	convMask      []byte
	melDur        time.Duration
	encStemDur    time.Duration
	encChunksDur  time.Duration
	phaseSwapDur  time.Duration

	// Decoder reusable buffers (zero per-token heap allocations during decode).
	predX          []byte
	predH0In       []byte
	predC0In       []byte
	predH1In       []byte
	predC1In       []byte
	predH0Out      []byte
	predC0Out      []byte
	predH1Out      []byte
	predC1Out      []byte
	jointEncT      []byte
	jointPredU     []byte
	jointLogitsBuf []byte
	predIn         [][]byte
	predOut        [][]byte
	jointIn        [][]byte
	jointOut       [][]byte
	logits         []float32
	predStepDur    time.Duration
	jointStepDur   time.Duration

	closed bool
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

// PackMelSurface packs a [tMel, numMelBins] row-major float32 Mel spectrogram into
// a [1, 1, tMel, numMelBins] FP16 ANE surface, canonicalizing -0.0 (0x8000) to +0.0.
func PackMelSurface(dst []byte, mel []float32, tMel, numMelBins int) error {
	wantElems := tMel * numMelBins
	if len(mel) != wantElems {
		return fmt.Errorf("mel spectrogram length %d != expected %d (%dx%d)", len(mel), wantElems, tMel, numMelBins)
	}
	wantDst := SurfSpan(1, tMel, numMelBins)
	if len(dst) != wantDst {
		return fmt.Errorf("mel surface size %d != expected %d", len(dst), wantDst)
	}
	rowStride := SurfRow(numMelBins)
	clear(dst)
	for t := 0; t < tMel; t++ {
		srcBase := t * numMelBins
		dstBase := t * rowStride
		for m := 0; m < numMelBins; m++ {
			u := canonicalizeFP16(fp16.FromFloat32(mel[srcBase+m]))
			binary.LittleEndian.PutUint16(dst[dstBase+2*m:], u)
		}
	}
	return nil
}

// FillEncMasks populates enc_mask [1, 1, 1, tEnc] (0.0 for valid frames, maskFP16 for padding)
// and conv_mask [1, 1, 1, tEnc] (1.0 for valid frames, 0.0 for padding), canonicalizing -0.0 -> +0.0.
func FillEncMasks(encMaskDst, convMaskDst []byte, validEncLen, tEnc int, maskFP16 uint16) error {
	wantBytes := SurfRow(tEnc)
	if len(encMaskDst) != wantBytes {
		return fmt.Errorf("enc_mask size %d != expected %d", len(encMaskDst), wantBytes)
	}
	if len(convMaskDst) != wantBytes {
		return fmt.Errorf("conv_mask size %d != expected %d", len(convMaskDst), wantBytes)
	}
	maskFP16 = canonicalizeFP16(maskFP16)
	oneFP16 := fp16.FromFloat32(1.0)
	clear(encMaskDst)
	clear(convMaskDst)
	if validEncLen < 0 {
		validEncLen = 0
	}
	if validEncLen > tEnc {
		validEncLen = tEnc
	}
	for t := 0; t < validEncLen; t++ {
		binary.LittleEndian.PutUint16(convMaskDst[2*t:], oneFP16)
	}
	// If validEncLen == 0, keep column 0 unmasked in enc_mask so Softmax never sees all-masked rows.
	maskStart := validEncLen
	if maskStart < 1 {
		maskStart = 1
	}
	for t := maskStart; t < tEnc; t++ {
		binary.LittleEndian.PutUint16(encMaskDst[2*t:], maskFP16)
	}
	return nil
}

// packPredEmbeddingFast writes FP16 embed[tokenID] into a pre-zeroed [1, predHidden, 1, 1]
// ANE surface without re-clearing the 62 zero padding bytes per channel.
func packPredEmbeddingFast(dst []byte, embed []byte, tokenID int32, predHidden int) error {
	if tokenID < 0 {
		return fmt.Errorf("token id %d out of range", tokenID)
	}
	rowBytes := predHidden * 2
	tokOff := int(tokenID) * rowBytes
	if tokOff+rowBytes > len(embed) {
		return fmt.Errorf("token id %d exceeds embedding table (%d bytes)", tokenID, len(embed))
	}
	wantDst := SurfSpan(predHidden, 1, 1)
	if len(dst) != wantDst {
		return fmt.Errorf("pred x_t surface size %d != expected %d", len(dst), wantDst)
	}
	for c := 0; c < predHidden; c++ {
		u := canonicalizeFP16(binary.LittleEndian.Uint16(embed[tokOff+2*c:]))
		binary.LittleEndian.PutUint16(dst[c*RowAlignBytes:], u)
	}
	return nil
}

// copyCanonicalStateFast copies the live FP16 lane (element 0 of each 64-byte channel row)
// from a [1, hidden, 1, 1] source surface into a pre-zeroed destination surface,
// canonicalizing -0.0 -> +0.0.
func copyCanonicalStateFast(dst, src []byte, hidden int, canonicalize bool) {
	if canonicalize {
		for c := 0; c < hidden; c++ {
			off := c * RowAlignBytes
			u := canonicalizeFP16(binary.LittleEndian.Uint16(src[off:]))
			binary.LittleEndian.PutUint16(dst[off:], u)
		}
		return
	}
	for c := 0; c < hidden; c++ {
		off := c * RowAlignBytes
		dst[off] = src[off]
		dst[off+1] = src[off+1]
	}
}

// extractEncFrameFast extracts time frame t from encProj [1, jointHidden, 1, tEnc] into a
// pre-zeroed [1, jointHidden, 1, 1] surface without clearing trailing 62-byte row padding.
func extractEncFrameFast(dst []byte, encProj []byte, t, jointHidden, tEnc int, canonicalize bool) error {
	if t < 0 || t >= tEnc {
		return fmt.Errorf("encoder frame %d out of range [0, %d)", t, tEnc)
	}
	wantSrc := SurfSpan(jointHidden, 1, tEnc)
	if len(encProj) != wantSrc {
		return fmt.Errorf("encProj surface size %d != expected %d", len(encProj), wantSrc)
	}
	wantDst := SurfSpan(jointHidden, 1, 1)
	if len(dst) != wantDst {
		return fmt.Errorf("enc_t surface size %d != expected %d", len(dst), wantDst)
	}
	rowStride := SurfRow(tEnc)
	if canonicalize {
		for c := 0; c < jointHidden; c++ {
			u := canonicalizeFP16(binary.LittleEndian.Uint16(encProj[c*rowStride+2*t:]))
			binary.LittleEndian.PutUint16(dst[c*RowAlignBytes:], u)
		}
		return nil
	}
	for c := 0; c < jointHidden; c++ {
		srcOff := c*rowStride + 2*t
		dstOff := c * RowAlignBytes
		dst[dstOff] = encProj[srcOff]
		dst[dstOff+1] = encProj[srcOff+1]
	}
	return nil
}

// PackPredEmbedding packs FP16 embed[tokenID] into a [1, predHidden, 1, 1] ANE surface,
// canonicalizing -0.0 (0x8000) to +0.0.
func PackPredEmbedding(dst []byte, embed []byte, tokenID int32, predHidden int) error {
	if tokenID < 0 {
		return fmt.Errorf("token id %d out of range", tokenID)
	}
	rowBytes := predHidden * 2
	tokOff := int(tokenID) * rowBytes
	if tokOff+rowBytes > len(embed) {
		return fmt.Errorf("token id %d exceeds embedding table (%d bytes)", tokenID, len(embed))
	}
	wantDst := SurfSpan(predHidden, 1, 1)
	if len(dst) != wantDst {
		return fmt.Errorf("pred x_t surface size %d != expected %d", len(dst), wantDst)
	}
	clear(dst)
	for c := 0; c < predHidden; c++ {
		u := canonicalizeFP16(binary.LittleEndian.Uint16(embed[tokOff+2*c:]))
		binary.LittleEndian.PutUint16(dst[c*RowAlignBytes:], u)
	}
	return nil
}

// ExtractEncFrame extracts time frame t from the fused encoder projection surface
// encProj [1, jointHidden, 1, tEnc] into a [1, jointHidden, 1, 1] ANE surface,
// canonicalizing -0.0 (0x8000) to +0.0.
func ExtractEncFrame(dst []byte, encProj []byte, t, jointHidden, tEnc int) error {
	if t < 0 || t >= tEnc {
		return fmt.Errorf("encoder frame %d out of range [0, %d)", t, tEnc)
	}
	wantSrc := SurfSpan(jointHidden, 1, tEnc)
	if len(encProj) != wantSrc {
		return fmt.Errorf("encProj surface size %d != expected %d", len(encProj), wantSrc)
	}
	wantDst := SurfSpan(jointHidden, 1, 1)
	if len(dst) != wantDst {
		return fmt.Errorf("enc_t surface size %d != expected %d", len(dst), wantDst)
	}
	rowStride := SurfRow(tEnc)
	clear(dst)
	for c := 0; c < jointHidden; c++ {
		u := canonicalizeFP16(binary.LittleEndian.Uint16(encProj[c*rowStride+2*t:]))
		binary.LittleEndian.PutUint16(dst[c*RowAlignBytes:], u)
	}
	return nil
}

// UnpackJointLogits unpacks FP16 logits from a [1, jointOutDim, 1, 1] ANE surface into dst.
func UnpackJointLogits(dst []float32, surf []byte) error {
	n := len(dst)
	wantBytes := SurfSpan(n, 1, 1)
	if len(surf) != wantBytes {
		return fmt.Errorf("joint logits surface size %d != expected %d", len(surf), wantBytes)
	}
	for i := 0; i < n; i++ {
		u := binary.LittleEndian.Uint16(surf[i*RowAlignBytes:])
		dst[i] = fp16.ToFloat32(u)
	}
	return nil
}

// GreedyArgmax returns the lowest index with the maximum non-NaN, non-(-Inf) value.
// Returns an error if vals is empty or every entry is NaN or -Inf.
func GreedyArgmax(vals []float32) (int, error) {
	bestIdx := 0
	bestVal := float32(math.Inf(-1))
	found := false
	for i, v := range vals {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), -1) {
			continue
		}
		if !found || v > bestVal {
			bestVal = v
			bestIdx = i
			found = true
		}
	}
	if !found {
		return 0, errors.New("no valid logit available (all NaN or -Inf)")
	}
	return bestIdx, nil
}

// DetokenizeSentencePiece decodes SentencePiece BPE token IDs using vocab, replacing
// U+2581 ('▁') with ASCII space and trimming a single leading space.
func DetokenizeSentencePiece(vocab []string, ids []int32, blankID int32) string {
	var b strings.Builder
	for _, id := range ids {
		if id == blankID || id < 0 || int(id) >= len(vocab) {
			continue
		}
		b.WriteString(vocab[id])
	}
	s := strings.ReplaceAll(b.String(), spMetaspace, " ")
	return strings.TrimPrefix(s, " ")
}

func loadParakeetVocab(m *ParakeetManifest) ([]string, error) {
	if m.VocabPath != "" {
		vp := m.ResolvePath(m.VocabPath)
		raw, err := os.ReadFile(vp)
		if err != nil {
			if m.TokenizerPath == nil || *m.TokenizerPath == "" {
				return nil, fmt.Errorf("read vocab %q: %w", vp, err)
			}
		} else {
			var vocab []string
			if err := json.Unmarshal(raw, &vocab); err != nil {
				return nil, fmt.Errorf("parse vocab %q: %w", vp, err)
			}
			if len(vocab) != m.VocabSize {
				return nil, fmt.Errorf("vocab %q length %d != manifest vocab_size %d", vp, len(vocab), m.VocabSize)
			}
			return vocab, nil
		}
	}

	if m.TokenizerPath == nil || *m.TokenizerPath == "" {
		return nil, errors.New("manifest missing readable vocab_path and tokenizer_path")
	}
	tp := m.ResolvePath(*m.TokenizerPath)
	raw, err := os.ReadFile(tp)
	if err != nil {
		return nil, fmt.Errorf("read tokenizer %q: %w", tp, err)
	}
	var tokDoc struct {
		Model struct {
			Vocab json.RawMessage `json:"vocab"`
		} `json:"model"`
	}
	if err := json.Unmarshal(raw, &tokDoc); err != nil {
		return nil, fmt.Errorf("parse tokenizer %q: %w", tp, err)
	}
	// Support both {"piece": id} map and [["piece", score], ...] list forms.
	var vmap map[string]int
	if err := json.Unmarshal(tokDoc.Model.Vocab, &vmap); err == nil && len(vmap) > 0 {
		vocab := make([]string, len(vmap))
		seen := make([]bool, len(vmap))
		for piece, idx := range vmap {
			if idx < 0 || idx >= len(vocab) {
				return nil, fmt.Errorf("tokenizer %q vocab id %d out of range [0, %d)", tp, idx, len(vocab))
			}
			vocab[idx] = piece
			seen[idx] = true
		}
		for i, ok := range seen {
			if !ok {
				return nil, fmt.Errorf("tokenizer %q missing vocab id %d", tp, i)
			}
		}
		if len(vocab) != m.VocabSize {
			return nil, fmt.Errorf("tokenizer %q vocab length %d != manifest vocab_size %d", tp, len(vocab), m.VocabSize)
		}
		return vocab, nil
	}
	var vlist []json.RawMessage
	if err := json.Unmarshal(tokDoc.Model.Vocab, &vlist); err == nil && len(vlist) > 0 {
		vocab := make([]string, len(vlist))
		for i, item := range vlist {
			var s string
			if err := json.Unmarshal(item, &s); err == nil {
				vocab[i] = s
				continue
			}
			var pair []json.RawMessage
			if err := json.Unmarshal(item, &pair); err != nil || len(pair) == 0 {
				return nil, fmt.Errorf("tokenizer %q unsupported vocab entry[%d]", tp, i)
			}
			if err := json.Unmarshal(pair[0], &s); err != nil {
				return nil, fmt.Errorf("tokenizer %q unsupported vocab entry[%d][0]", tp, i)
			}
			vocab[i] = s
		}
		if len(vocab) != m.VocabSize {
			return nil, fmt.Errorf("tokenizer %q vocab length %d != manifest vocab_size %d", tp, len(vocab), m.VocabSize)
		}
		return vocab, nil
	}
	return nil, fmt.Errorf("tokenizer %q missing valid model.vocab", tp)
}

// ErrNoMatchingDevice is returned when no compatible Linux accel/ane device is available.
var ErrNoMatchingDevice = ane.ErrNoMatchingDevice

// Open loads a Parakeet-TDT model bundle using the Linux accel/ane transport.
func Open(modelPath string, opts EngineOptions) (*ParakeetEngine, error) {
	return OpenParakeetEngine(ane.LinuxTransport{}, modelPath, opts)
}

// OpenParakeetEngine loads a Parakeet-TDT model bundle, validates all weights and chain
// surface geometries, prepares persistent ANE chains atomically (with full LIFO rollback
// on error), and automatically enters phase-swapped or streaming-encode mode if the ANE
// loaded-program slot limit is reached (ENOSPC).
func OpenParakeetEngine(tr ane.Transport, modelPath string, opts EngineOptions) (*ParakeetEngine, error) {
	if tr == nil {
		return nil, errors.New("nil ane.Transport")
	}
	manifest, err := LoadParakeetManifest(modelPath)
	if err != nil {
		return nil, err
	}
	vocab, err := loadParakeetVocab(manifest)
	if err != nil {
		return nil, err
	}

	embedPath := manifest.ResolvePath(manifest.EmbedPath)
	embed, err := os.ReadFile(embedPath)
	if err != nil {
		return nil, fmt.Errorf("read embed table %q: %w", embedPath, err)
	}
	wantEmbedBytes := (manifest.VocabSize + 1) * manifest.PredHidden * 2
	if len(embed) != wantEmbedBytes {
		return nil, fmt.Errorf("embed table %q size %d != expected %d", embedPath, len(embed), wantEmbedBytes)
	}
	canonicalizeFP16Bytes(embed)

	melPlan, err := NewMelPlan(manifest.Mel)
	if err != nil {
		return nil, fmt.Errorf("init mel plan: %w", err)
	}

	e := &ParakeetEngine{
		tr:            tr,
		prepOpts:      ane.ChainPrepareOptions{Device: opts.Device, InPlace: opts.InPlace},
		manifest:      manifest,
		vocab:         vocab,
		embed:         embed,
		maskFP16:      canonicalizeFP16(fp16.FromFloat32(manifest.EffectiveMaskValue())),
		melPlan:       melPlan,
		melBytes:      SurfSpan(1, manifest.TMel, manifest.Mel.NumMelBins),
		encBytes:      SurfSpan(manifest.DModel, 1, manifest.TEnc),
		encProjBytes:  SurfSpan(manifest.JointHidden, 1, manifest.TEnc),
		encMaskBytes:  SurfRow(manifest.TEnc),
		convMaskBytes: SurfRow(manifest.TEnc),
		stateBytes:    SurfSpan(manifest.PredHidden, 1, 1),
		predBytes:     SurfSpan(manifest.JointHidden, 1, 1),
		logitsBytes:   SurfSpan(manifest.JointOutDim, 1, 1),
		logits:        make([]float32, manifest.JointOutDim),
	}
	ok := false
	defer func() {
		if !ok {
			_ = e.Close()
		}
	}()

	e.encBufA = make([]byte, e.encBytes)
	e.encBufB = make([]byte, e.encBytes)
	e.encProjBuf = make([]byte, e.encProjBytes)
	e.activeEncProj = e.encProjBuf
	e.encMask = make([]byte, e.encMaskBytes)
	e.convMask = make([]byte, e.convMaskBytes)

	e.predH0Out = make([]byte, e.stateBytes)
	e.predC0Out = make([]byte, e.stateBytes)
	e.predH1Out = make([]byte, e.stateBytes)
	e.predC1Out = make([]byte, e.stateBytes)
	e.jointLogitsBuf = make([]byte, e.logitsBytes)

	// 1. Try loading encode phase (enc_stem + all encoder_chunks).
	// On ENOSPC, the encoder alone exceeds the hardware loaded-program limit -> enable
	// phase-swapped streaming encode mode cleanly.
	if err := e.loadEncodeChains(); err != nil {
		if errors.Is(err, syscall.ENOSPC) {
			e.phaseSwapped = true
			e.streamEncode = true
		} else {
			return nil, err
		}
	}

	// 2. If encode loaded eagerly, attempt to also keep the 2-stage TDT decoder resident.
	// On ENOSPC, fall back to phase-swapped encode/decode while keeping encode ready.
	if e.encodeLoaded {
		if err := e.loadDecodeChains(); err != nil {
			if errors.Is(err, syscall.ENOSPC) {
				e.phaseSwapped = true
			} else {
				return nil, err
			}
		}
	}

	ok = true
	return e, nil
}

// Manifest returns the loaded ParakeetManifest.
func (e *ParakeetEngine) Manifest() *ParakeetManifest {
	if e == nil {
		return nil
	}
	return e.manifest
}

// Vocab returns the loaded SentencePiece piece table.
func (e *ParakeetEngine) Vocab() []string {
	if e == nil {
		return nil
	}
	return e.vocab
}

// ResidencyMode reports "resident", "phase-swapped", or "stream-encode".
func (e *ParakeetEngine) ResidencyMode() string {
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

// Reset zeroes all recurrent LSTM states and temporary decoder surfaces between utterances.
func (e *ParakeetEngine) Reset() {
	if e == nil || e.closed {
		return
	}
	for _, b := range [][]byte{
		e.predX, e.predH0In, e.predC0In, e.predH1In, e.predC1In,
		e.predH0Out, e.predC0Out, e.predH1Out, e.predC1Out,
		e.jointEncT, e.jointPredU, e.jointLogitsBuf,
	} {
		if b != nil {
			clear(b)
		}
	}
	if e.extPredPacked != nil {
		if b := e.extPredPacked.Bytes(); b != nil {
			clear(b)
		}
	}
	if e.extPredOut != nil {
		if b := e.extPredOut.Bytes(); b != nil {
			clear(b)
		}
	}
}

// EncodeMel executes the FastConformer encoder (enc_stem + all encoder_chunks, including
// fused joint.enc on the final chunk) on a [t_mel, num_mel_bins] Mel spectrogram.
func (e *ParakeetEngine) EncodeMel(mel []float32, validEncLen int) error {
	if e == nil || e.closed {
		return errors.New("engine is closed")
	}
	e.phaseSwapDur = 0
	e.encStemDur = 0
	e.encChunksDur = 0

	if e.streamEncode {
		if err := FillEncMasks(e.encMask, e.convMask, validEncLen, e.manifest.TEnc, e.maskFP16); err != nil {
			return err
		}
		if e.decodeLoaded {
			t0 := time.Now()
			if err := e.unloadDecodeChains(); err != nil {
				return fmt.Errorf("unload decode phase for streaming encode: %w", err)
			}
			e.phaseSwapDur += time.Since(t0)
		}
		e.activeEncProj = e.encProjBuf
		return e.encodeMelStreaming(mel)
	}

	if !e.encodeLoaded {
		t0 := time.Now()
		if e.decodeLoaded {
			if err := e.unloadDecodeChains(); err != nil {
				return fmt.Errorf("unload decode phase for encode: %w", err)
			}
		}
		if err := e.loadEncodeChains(); err != nil {
			return fmt.Errorf("load encode phase: %w", err)
		}
		e.phaseSwapDur += time.Since(t0)
	}

	if err := PackMelSurface(e.melSurf, mel, e.manifest.TMel, e.manifest.Mel.NumMelBins); err != nil {
		return err
	}

	if e.extEncodeActive {
		var encMaskDst, convMaskDst []byte
		if e.extEncMaskPack {
			mb := e.extEncMasks.Bytes()
			encMaskDst = mb[e.extEncMaskOff : e.extEncMaskOff+e.encMaskBytes]
			convMaskDst = mb[e.extConvMaskOff : e.extConvMaskOff+e.convMaskBytes]
		} else {
			encMaskDst = e.extEncMask.Bytes()
			convMaskDst = e.extConvMask.Bytes()
		}
		if err := FillEncMasks(encMaskDst, convMaskDst, validEncLen, e.manifest.TEnc, e.maskFP16); err != nil {
			return err
		}

		tEnc := time.Now()
		fenceFD, err := e.encStem.ExecSync(-1, true)
		if err != nil {
			return fmt.Errorf("enc_stem exec sync: %w", err)
		}
		for ci := range e.encoderChunks {
			isLast := ci == len(e.encoderChunks)-1
			nextFD, err := e.encoderChunks[ci].chain.ExecSync(fenceFD, !isLast)
			_ = e.tr.Close(int(fenceFD))
			if err != nil {
				if nextFD >= 0 {
					_ = e.tr.Close(int(nextFD))
				}
				return fmt.Errorf("encoder_chunks[%d] exec sync: %w", ci, err)
			}
			fenceFD = nextFD
		}
		e.encChunksDur = time.Since(tEnc)

		if e.phaseSwapped {
			// Preserve output before ensureDecodePhase unloads encode external surfaces.
			copy(e.encProjBuf, e.extEncProj.Bytes())
			e.activeEncProj = e.encProjBuf
		} else {
			e.activeEncProj = e.extEncProj.Bytes()
		}
		return nil
	}

	if err := FillEncMasks(e.encMask, e.convMask, validEncLen, e.manifest.TEnc, e.maskFP16); err != nil {
		return err
	}

	tStem := time.Now()
	if _, err := e.encStem.StepInto(e.encStemIn, e.encStemOut); err != nil {
		return fmt.Errorf("enc_stem step: %w", err)
	}
	e.encStemDur = time.Since(tStem)
	if len(e.encoderChunks) > 0 && e.encoderChunks[0].chain.RequiresNeNormInputs() {
		canonicalizeFP16Bytes(e.encBufA)
	}

	curIn, curOut := e.encBufA, e.encBufB
	for ci := range e.encoderChunks {
		ec := &e.encoderChunks[ci]
		ec.inputs[0] = curIn
		ec.inputs[1] = e.encMask
		ec.inputs[2] = e.convMask
		outBuf := curOut
		if ec.ref.IncludesJointEnc {
			outBuf = e.encProjBuf
		}
		ec.outputs[0] = outBuf

		tEnc := time.Now()
		if _, err := ec.chain.StepInto(ec.inputs, ec.outputs); err != nil {
			return fmt.Errorf("encoder_chunks[%d] step: %w", ci, err)
		}
		e.encChunksDur += time.Since(tEnc)
		if !ec.ref.IncludesJointEnc {
			if ci+1 < len(e.encoderChunks) && e.encoderChunks[ci+1].chain.RequiresNeNormInputs() {
				canonicalizeFP16Bytes(outBuf)
			}
			curIn, curOut = curOut, curIn
		}
	}
	e.activeEncProj = e.encProjBuf
	return nil
}

// runPredStep advances the 2-layer LSTM prediction network + joint.pred on tokenID,
// writing pred_u directly into joint_step's input[1] surface and updating (h0, c0, h1, c1).
func (e *ParakeetEngine) runPredStep(tokenID int32) error {
	if e.extDecodeActive {
		if err := packPredEmbeddingFast(e.predX, e.embed, tokenID, e.manifest.PredHidden); err != nil {
			return err
		}
		t0 := time.Now()
		if err := e.predStep.ExecDirect(); err != nil {
			return fmt.Errorf("pred_step(token=%d): %w", tokenID, err)
		}
		e.predStepDur += time.Since(t0)

		outBytes := e.extPredOut.Bytes()
		packedIn := e.extPredPacked.Bytes()
		h := e.manifest.PredHidden
		reqNorm := e.predStep.RequiresNeNormInputs()
		copyCanonicalStateFast(e.predH0In, outBytes[e.extPredStateOffs[0]:], h, reqNorm)
		copyCanonicalStateFast(packedIn[e.extPredInOffs[0]:], outBytes[e.extPredStateOffs[1]:], h, reqNorm)
		copyCanonicalStateFast(packedIn[e.extPredInOffs[1]:], outBytes[e.extPredStateOffs[2]:], h, reqNorm)
		copyCanonicalStateFast(packedIn[e.extPredInOffs[2]:], outBytes[e.extPredStateOffs[3]:], h, reqNorm)
		return nil
	}

	if err := PackPredEmbedding(e.predX, e.embed, tokenID, e.manifest.PredHidden); err != nil {
		return err
	}
	t0 := time.Now()
	if _, err := e.predStep.StepInto(e.predIn, e.predOut); err != nil {
		return fmt.Errorf("pred_step(token=%d): %w", tokenID, err)
	}
	e.predStepDur += time.Since(t0)

	if e.jointStep != nil && e.jointStep.RequiresNeNormInputs() {
		canonicalizeFP16Bytes(e.jointPredU)
	}
	reqNorm := e.predStep.RequiresNeNormInputs()
	copyCanonicalStateFast(e.predH0In, e.predH0Out, e.manifest.PredHidden, reqNorm)
	copyCanonicalStateFast(e.predC0In, e.predC0Out, e.manifest.PredHidden, reqNorm)
	copyCanonicalStateFast(e.predH1In, e.predH1Out, e.manifest.PredHidden, reqNorm)
	copyCanonicalStateFast(e.predC1In, e.predC1Out, e.manifest.PredHidden, reqNorm)
	return nil
}

// runJointStep computes TDT logits for the current jointEncT and jointPredU surfaces.
func (e *ParakeetEngine) runJointStep() error {
	t0 := time.Now()
	if e.jointDirectExec {
		if err := e.jointStep.ExecDirect(); err != nil {
			return fmt.Errorf("joint_step: %w", err)
		}
		e.jointStepDur += time.Since(t0)
		return UnpackJointLogits(e.logits, e.jointLogitsView)
	}
	if _, err := e.jointStep.StepInto(e.jointIn, e.jointOut); err != nil {
		return fmt.Errorf("joint_step: %w", err)
	}
	e.jointStepDur += time.Since(t0)
	return UnpackJointLogits(e.logits, e.jointLogitsBuf)
}

// TranscribeSamples runs the complete pure-Go pipeline: NeMo 128-Mel -> FastConformer
// encoder -> 100% resident TDT greedy decoder -> SentencePiece BPE detokenizer.
func (e *ParakeetEngine) TranscribeSamples(
	samples []float32,
	cfg TranscribeConfig,
	onToken func(id int32, chunk string),
) (*TranscribeResult, error) {
	if e == nil || e.closed {
		return nil, errors.New("engine is closed")
	}

	m := e.manifest
	maxSymbols := cfg.MaxSymbols
	if maxSymbols <= 0 {
		maxSymbols = m.MaxSymbols
	}

	tAll := time.Now()
	audioDurS := float64(len(samples)) / float64(m.Mel.SampleRate)
	bucketDurS := float64(m.TMel*m.Mel.HopLength) / float64(m.Mel.SampleRate)

	tMel := time.Now()
	mel, validMelLen, err := e.melPlan.Compute(samples, m.TMel)
	if err != nil {
		return nil, fmt.Errorf("compute nemo mel: %w", err)
	}
	e.melDur = time.Since(tMel)

	validEncLen := SubsampledEncLen(validMelLen, m.TEnc)
	res := &TranscribeResult{
		GeneratedTokens: []int32{},
		ResidencyMode:   e.ResidencyMode(),
		AudioDurationS:  audioDurS,
		BucketDurationS: bucketDurS,
		ValidMelLen:     validMelLen,
		TMel:            m.TMel,
		ValidEncLen:     validEncLen,
		TEnc:            m.TEnc,
		MelMS:           float64(e.melDur.Nanoseconds()) / 1e6,
	}

	// Empty or sub-frame audio -> return clean empty transcript without running ANE.
	if validEncLen == 0 {
		totalDur := time.Since(tAll)
		res.TotalMS = float64(totalDur.Nanoseconds()) / 1e6
		return res, nil
	}

	if err := e.EncodeMel(mel, validEncLen); err != nil {
		return nil, err
	}
	if err := e.ensureDecodePhase(); err != nil {
		return nil, err
	}

	e.Reset()
	e.predStepDur = 0
	e.jointStepDur = 0
	tDecode := time.Now()

	// Initial prediction step on blank_id (zero embedding) with zero LSTM states.
	if err := e.runPredStep(m.BlankID); err != nil {
		return nil, err
	}
	predSteps := 1
	jointSteps := 0
	blankID := m.BlankID
	nTokenLogits := m.VocabSize + 1
	durations := m.Durations

	generated := make([]int32, 0, 64)
	strippedLeadingSpace := false

	t := 0
	loadedFrame := -1
	symbolsOnFrame := 0

	jointReqNorm := e.jointStep != nil && e.jointStep.RequiresNeNormInputs()
	for t < validEncLen {
		if t != loadedFrame {
			if err := extractEncFrameFast(e.jointEncT, e.activeEncProj, t, m.JointHidden, m.TEnc, jointReqNorm); err != nil {
				return nil, err
			}
			loadedFrame = t
		}
		if err := e.runJointStep(); err != nil {
			return nil, err
		}
		jointSteps++

		tokIdx, err := GreedyArgmax(e.logits[:nTokenLogits])
		if err != nil {
			return nil, fmt.Errorf("tdt token argmax at t=%d: %w", t, err)
		}
		durIdx, err := GreedyArgmax(e.logits[nTokenLogits:])
		if err != nil {
			return nil, fmt.Errorf("tdt duration argmax at t=%d: %w", t, err)
		}
		skip := durations[durIdx]
		tokID := int32(tokIdx)

		if tokID != blankID {
			generated = append(generated, tokID)
			if onToken != nil && int(tokID) < len(e.vocab) {
				piece := strings.ReplaceAll(e.vocab[tokID], spMetaspace, " ")
				if !strippedLeadingSpace && piece != "" {
					piece = strings.TrimPrefix(piece, " ")
					strippedLeadingSpace = true
				}
				if piece != "" {
					onToken(tokID, piece)
				}
			}

			if err := e.runPredStep(tokID); err != nil {
				return nil, err
			}
			predSteps++

			if skip == 0 {
				symbolsOnFrame++
				if symbolsOnFrame >= maxSymbols {
					t++
					symbolsOnFrame = 0
				}
			} else {
				t += skip
				symbolsOnFrame = 0
			}
		} else {
			if skip <= 0 {
				skip = 1
			}
			t += skip
			symbolsOnFrame = 0
		}
	}

	decodeDur := time.Since(tDecode)
	totalDur := time.Since(tAll)

	res.Text = DetokenizeSentencePiece(e.vocab, generated, blankID)
	res.GeneratedTokens = generated
	res.ResidencyMode = e.ResidencyMode()
	res.EncoderStemMS = float64(e.encStemDur.Nanoseconds()) / 1e6
	res.EncoderMS = float64(e.encChunksDur.Nanoseconds()) / 1e6
	res.PhaseSwapMS = float64(e.phaseSwapDur.Nanoseconds()) / 1e6
	res.DecodeMS = float64(decodeDur.Nanoseconds()) / 1e6
	res.PredStepMS = float64(e.predStepDur.Nanoseconds()) / 1e6
	res.JointStepMS = float64(e.jointStepDur.Nanoseconds()) / 1e6
	res.TotalMS = float64(totalDur.Nanoseconds()) / 1e6
	res.JointSteps = jointSteps
	res.PredSteps = predSteps
	res.GeneratedCount = len(generated)

	if decodeDur > 0 && len(generated) > 0 {
		decodeS := decodeDur.Seconds()
		res.DecodeTokS = float64(len(generated)) / decodeS
		res.DecodeMSPerTok = res.DecodeMS / float64(len(generated))
	}
	if totalDur > 0 {
		totalS := totalDur.Seconds()
		if audioDurS > 0 {
			res.RTF = totalS / audioDurS
			res.RealtimeFactor = audioDurS / totalS
		}
		if bucketDurS > 0 {
			res.BucketRTF = totalS / bucketDurS
			res.BucketSpeedup = bucketDurS / totalS
		}
	}
	return res, nil
}

// TranscribeWAV loads a 16-bit PCM WAV file at manifest.Mel.SampleRate Hz and transcribes it.
func (e *ParakeetEngine) TranscribeWAV(
	wavPath string,
	cfg TranscribeConfig,
	onToken func(id int32, chunk string),
) (*TranscribeResult, error) {
	if e == nil || e.closed {
		return nil, errors.New("engine is closed")
	}
	samples, err := ReadWAVMono(wavPath, e.manifest.Mel.SampleRate)
	if err != nil {
		return nil, err
	}
	return e.TranscribeSamples(samples, cfg, onToken)
}
