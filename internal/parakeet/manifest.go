package parakeet

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"

	"github.com/aurora-silicon/vane/pkg/fp16"
)

const (
	ParakeetManifestVersion = 1
	DefaultMaskValue        = float32(-1000.0)
	RowAlignBytes           = 64
)

// MelConfig describes the NeMo FilterbankFeatures 128-Mel frontend parameters in manifest.json.
type MelConfig struct {
	SampleRate   int     `json:"sample_rate"`
	NumMelBins   int     `json:"num_mel_bins"`
	NFFT         int     `json:"n_fft"`
	WinLength    int     `json:"win_length"`
	HopLength    int     `json:"hop_length"`
	Preemphasis  float64 `json:"preemphasis"`
	Window       string  `json:"window"`
	MelScale     string  `json:"mel_scale"`
	LogZeroGuard float64 `json:"log_zero_guard"`
	Normalize    string  `json:"normalize"`
	NormEps      float64 `json:"norm_eps"`
}

// EncStemRef locates the compiled enc_stem chain and its tensor shapes.
type EncStemRef struct {
	Chain       string `json:"chain"`
	InputShape  []int  `json:"input_shape"`
	OutputShape []int  `json:"output_shape"`
}

// EncoderChunkInputShapes records expected input tensor shapes for an encoder chunk.
type EncoderChunkInputShapes struct {
	X        []int `json:"x"`
	EncMask  []int `json:"enc_mask"`
	ConvMask []int `json:"conv_mask"`
}

// EncoderChunkRef locates one compiled ANE FastConformer encoder chunk.
type EncoderChunkRef struct {
	Chain            string                  `json:"chain"`
	LayerStart       int                     `json:"layer_start"`
	LayerCount       int                     `json:"layer_count"`
	IncludesJointEnc bool                    `json:"includes_joint_enc"`
	InputShapes      EncoderChunkInputShapes `json:"input_shapes"`
	OutputShape      []int                   `json:"output_shape"`
}

// PredStepRef locates the compiled 2-layer LSTM prediction step + joint.pred chain.
type PredStepRef struct {
	Chain       string   `json:"chain"`
	InputNames  []string `json:"input_names"`
	OutputNames []string `json:"output_names"`
	StateShape  []int    `json:"state_shape"`
	PredShape   []int    `json:"pred_shape"`
}

// JointStepRef locates the compiled TDT joint network chain.
type JointStepRef struct {
	Chain       string   `json:"chain"`
	InputNames  []string `json:"input_names"`
	InputShape  []int    `json:"input_shape"`
	OutputShape []int    `json:"output_shape"`
}

// ParakeetManifest describes an exported ANE Parakeet-TDT model bundle (manifest.json).
type ParakeetManifest struct {
	Version                 int               `json:"version"`
	ModelType               string            `json:"model_type"`
	ModelName               string            `json:"model_name,omitempty"`
	SourceFormat            string            `json:"source_format,omitempty"`
	Target                  string            `json:"target,omitempty"`
	DType                   string            `json:"dtype,omitempty"`
	Quant                   string            `json:"quant,omitempty"`
	EncoderQuant            string            `json:"encoder_quant,omitempty"`
	DecoderQuant            string            `json:"decoder_quant,omitempty"`
	JointQuant              string            `json:"joint_quant,omitempty"`
	DModel                  int               `json:"d_model"`
	IntermediateSize        int               `json:"intermediate_size"`
	NumHeads                int               `json:"num_heads"`
	HeadDim                 int               `json:"head_dim"`
	EncoderLayers           int               `json:"encoder_layers"`
	ConvKernelSize          int               `json:"conv_kernel_size"`
	SubsamplingFactor       int               `json:"subsampling_factor"`
	SubsamplingConvChannels int               `json:"subsampling_conv_channels"`
	PredHidden              int               `json:"pred_hidden"`
	PredLayers              int               `json:"pred_layers"`
	JointHidden             int               `json:"joint_hidden"`
	VocabSize               int               `json:"vocab_size"`
	BlankID                 int32             `json:"blank_id"`
	Durations               []int             `json:"durations"`
	JointOutDim             int               `json:"joint_out_dim"`
	MaxSymbols              int               `json:"max_symbols"`
	TMel                    int               `json:"t_mel"`
	TEnc                    int               `json:"t_enc"`
	Mel                     MelConfig         `json:"mel"`
	LNEps                   float64           `json:"ln_eps"`
	BNEps                   float64           `json:"bn_eps"`
	LNPrescale              float32           `json:"ln_prescale"`
	MaskValue               float32           `json:"mask_value"`
	EmbedPath               string            `json:"embed_path"`
	EmbedShape              []int             `json:"embed_shape"`
	VocabPath               string            `json:"vocab_path"`
	TokenizerPath           *string           `json:"tokenizer_path"`
	EncStem                 EncStemRef        `json:"enc_stem"`
	EncoderChunks           []EncoderChunkRef `json:"encoder_chunks"`
	PredStep                PredStepRef       `json:"pred_step"`
	JointStep               JointStepRef      `json:"joint_step"`
	BaseDir                 string            `json:"-"`
}

// AlignUp rounds n up to a multiple of align (when align > 0).
func AlignUp(n, align int) int {
	if align <= 0 {
		return n
	}
	rem := n % align
	if rem == 0 {
		return n
	}
	return n + (align - rem)
}

// SurfRow returns the 64-byte-aligned row stride in bytes for w FP16 elements.
func SurfRow(w int) int {
	return AlignUp(2*w, RowAlignBytes)
}

// SurfPlane returns the byte stride of one [h, w] FP16 spatial plane.
func SurfPlane(h, w int) int {
	return h * SurfRow(w)
}

// SurfSpan returns the total byte size of a [1, c, h, w] FP16 ANE CHW surface.
func SurfSpan(c, h, w int) int {
	return c * SurfPlane(h, w)
}

// EffectiveMaskValue returns MaskValue or DefaultMaskValue (-1000.0) when unset.
func (m *ParakeetManifest) EffectiveMaskValue() float32 {
	if m == nil || m.MaskValue == 0 {
		return DefaultMaskValue
	}
	return m.MaskValue
}

// ResolvePath resolves p against m.BaseDir when p is relative.
func (m *ParakeetManifest) ResolvePath(p string) string {
	if p == "" || filepath.IsAbs(p) || m == nil || m.BaseDir == "" {
		return p
	}
	return filepath.Join(m.BaseDir, p)
}

func intsEqual(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func stringsEqual(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func isPowerOfTwo(n int) bool {
	return n > 0 && (n&(n-1)) == 0
}

// Validate checks all ParakeetManifest fields, invariants, Mel parameters, shapes, and chunk coverage.
func (m *ParakeetManifest) Validate() error {
	if m == nil {
		return errors.New("nil ParakeetManifest")
	}
	if m.Version != ParakeetManifestVersion {
		return fmt.Errorf("parakeet manifest version %d unsupported (expected %d)", m.Version, ParakeetManifestVersion)
	}
	if m.ModelType != "parakeet_tdt" {
		return fmt.Errorf("parakeet manifest model_type %q unsupported (expected \"parakeet_tdt\")", m.ModelType)
	}
	if m.DType != "" && m.DType != "fp16" {
		return fmt.Errorf("parakeet manifest dtype %q unsupported (expected \"fp16\")", m.DType)
	}
	if m.DModel <= 0 {
		return fmt.Errorf("parakeet manifest d_model %d must be positive", m.DModel)
	}
	if m.IntermediateSize <= 0 {
		return fmt.Errorf("parakeet manifest intermediate_size %d must be positive", m.IntermediateSize)
	}
	if m.NumHeads <= 0 {
		return fmt.Errorf("parakeet manifest num_heads %d must be positive", m.NumHeads)
	}
	if m.HeadDim <= 0 {
		return fmt.Errorf("parakeet manifest head_dim %d must be positive", m.HeadDim)
	}
	if m.NumHeads*m.HeadDim != m.DModel {
		return fmt.Errorf("parakeet manifest num_heads (%d) * head_dim (%d) != d_model (%d)",
			m.NumHeads, m.HeadDim, m.DModel)
	}
	if m.EncoderLayers <= 0 {
		return fmt.Errorf("parakeet manifest encoder_layers %d must be positive", m.EncoderLayers)
	}
	if m.ConvKernelSize <= 0 || m.ConvKernelSize%2 == 0 {
		return fmt.Errorf("parakeet manifest conv_kernel_size %d must be a positive odd integer", m.ConvKernelSize)
	}
	if m.SubsamplingFactor != 8 {
		return fmt.Errorf("parakeet manifest subsampling_factor %d unsupported (expected 8)", m.SubsamplingFactor)
	}
	if m.SubsamplingConvChannels <= 0 {
		return fmt.Errorf("parakeet manifest subsampling_conv_channels %d must be positive", m.SubsamplingConvChannels)
	}
	if m.PredHidden <= 0 {
		return fmt.Errorf("parakeet manifest pred_hidden %d must be positive", m.PredHidden)
	}
	if m.PredLayers != 2 {
		return fmt.Errorf("parakeet manifest pred_layers %d unsupported (expected 2)", m.PredLayers)
	}
	if m.JointHidden <= 0 {
		return fmt.Errorf("parakeet manifest joint_hidden %d must be positive", m.JointHidden)
	}
	if m.VocabSize <= 0 {
		return fmt.Errorf("parakeet manifest vocab_size %d must be positive", m.VocabSize)
	}
	if int(m.BlankID) != m.VocabSize {
		return fmt.Errorf("parakeet manifest blank_id %d != expected vocab_size %d", m.BlankID, m.VocabSize)
	}
	if len(m.Durations) == 0 {
		return errors.New("parakeet manifest durations must be non-empty")
	}
	for i, d := range m.Durations {
		if d < 0 {
			return fmt.Errorf("parakeet manifest durations[%d] = %d must be >= 0", i, d)
		}
	}
	wantJointOut := m.VocabSize + 1 + len(m.Durations)
	if m.JointOutDim != wantJointOut {
		return fmt.Errorf("parakeet manifest joint_out_dim %d != expected %d (vocab_size+1+len(durations))",
			m.JointOutDim, wantJointOut)
	}
	if m.MaxSymbols <= 0 {
		return fmt.Errorf("parakeet manifest max_symbols %d must be positive", m.MaxSymbols)
	}
	if m.TMel <= 0 || m.TMel%m.SubsamplingFactor != 0 {
		return fmt.Errorf("parakeet manifest t_mel %d must be a positive multiple of %d", m.TMel, m.SubsamplingFactor)
	}
	if m.TEnc != m.TMel/m.SubsamplingFactor || m.TEnc < 2 {
		return fmt.Errorf("parakeet manifest t_enc %d != expected t_mel/%d (%d)",
			m.TEnc, m.SubsamplingFactor, m.TMel/m.SubsamplingFactor)
	}

	// Validate Mel frontend config.
	if m.Mel.SampleRate <= 0 {
		return fmt.Errorf("parakeet manifest mel.sample_rate %d must be positive", m.Mel.SampleRate)
	}
	if m.Mel.NumMelBins <= 0 || m.Mel.NumMelBins%m.SubsamplingFactor != 0 {
		return fmt.Errorf("parakeet manifest mel.num_mel_bins %d must be a positive multiple of %d",
			m.Mel.NumMelBins, m.SubsamplingFactor)
	}
	if !isPowerOfTwo(m.Mel.NFFT) || m.Mel.NFFT < 2 {
		return fmt.Errorf("parakeet manifest mel.n_fft %d must be a power of 2 >= 2", m.Mel.NFFT)
	}
	if m.Mel.WinLength <= 0 || m.Mel.WinLength > m.Mel.NFFT {
		return fmt.Errorf("parakeet manifest mel.win_length %d must be in [1, %d]", m.Mel.WinLength, m.Mel.NFFT)
	}
	if m.Mel.HopLength <= 0 {
		return fmt.Errorf("parakeet manifest mel.hop_length %d must be positive", m.Mel.HopLength)
	}
	if math.IsNaN(m.Mel.Preemphasis) || math.IsInf(m.Mel.Preemphasis, 0) || m.Mel.Preemphasis < 0 || m.Mel.Preemphasis >= 1 {
		return fmt.Errorf("parakeet manifest mel.preemphasis %v must be finite in [0, 1)", m.Mel.Preemphasis)
	}
	if m.Mel.Window != "" && m.Mel.Window != "hann_symmetric" {
		return fmt.Errorf("parakeet manifest mel.window %q unsupported (expected \"hann_symmetric\")", m.Mel.Window)
	}
	if m.Mel.MelScale != "" && m.Mel.MelScale != "slaney" {
		return fmt.Errorf("parakeet manifest mel.mel_scale %q unsupported (expected \"slaney\")", m.Mel.MelScale)
	}
	if math.IsNaN(m.Mel.LogZeroGuard) || math.IsInf(m.Mel.LogZeroGuard, 0) || m.Mel.LogZeroGuard <= 0 {
		return fmt.Errorf("parakeet manifest mel.log_zero_guard %v must be finite and positive", m.Mel.LogZeroGuard)
	}
	if m.Mel.Normalize != "" && m.Mel.Normalize != "per_feature_ddof1" {
		return fmt.Errorf("parakeet manifest mel.normalize %q unsupported (expected \"per_feature_ddof1\")", m.Mel.Normalize)
	}
	if math.IsNaN(m.Mel.NormEps) || math.IsInf(m.Mel.NormEps, 0) || m.Mel.NormEps <= 0 {
		return fmt.Errorf("parakeet manifest mel.norm_eps %v must be finite and positive", m.Mel.NormEps)
	}

	// Validate numerical epsilons, prescale, and mask_value (reject negative/NaN/Inf).
	if math.IsNaN(m.LNEps) || math.IsInf(m.LNEps, 0) || m.LNEps < 0 {
		return fmt.Errorf("parakeet manifest ln_eps %v must be finite and >= 0", m.LNEps)
	}
	if math.IsNaN(m.BNEps) || math.IsInf(m.BNEps, 0) || m.BNEps < 0 {
		return fmt.Errorf("parakeet manifest bn_eps %v must be finite and >= 0", m.BNEps)
	}
	if math.IsNaN(float64(m.LNPrescale)) || math.IsInf(float64(m.LNPrescale), 0) || m.LNPrescale <= 0 {
		return fmt.Errorf("parakeet manifest ln_prescale %v must be finite and positive", m.LNPrescale)
	}
	if !fp16.IsFinite(fp16.FromFloat32(m.LNPrescale)) {
		return fmt.Errorf("parakeet manifest ln_prescale %v overflows IEEE-754 binary16", m.LNPrescale)
	}
	if math.IsNaN(float64(m.MaskValue)) || math.IsInf(float64(m.MaskValue), 0) || m.MaskValue >= 0 {
		return fmt.Errorf("parakeet manifest mask_value %v must be finite and negative", m.MaskValue)
	}
	if !fp16.IsFinite(fp16.FromFloat32(m.MaskValue)) {
		return fmt.Errorf("parakeet manifest mask_value %v overflows IEEE-754 binary16", m.MaskValue)
	}

	// Validate asset paths and shapes.
	if m.EmbedPath == "" {
		return errors.New("parakeet manifest missing embed_path")
	}
	if len(m.EmbedShape) > 0 && !intsEqual(m.EmbedShape, []int{m.VocabSize + 1, m.PredHidden}) {
		return fmt.Errorf("parakeet manifest embed_shape %v != expected [%d %d]",
			m.EmbedShape, m.VocabSize+1, m.PredHidden)
	}
	if m.VocabPath == "" && (m.TokenizerPath == nil || *m.TokenizerPath == "") {
		return errors.New("parakeet manifest requires vocab_path or tokenizer_path")
	}

	// Validate enc_stem.
	if m.EncStem.Chain == "" {
		return errors.New("parakeet manifest missing enc_stem.chain")
	}
	wantStemIn := []int{1, 1, m.TMel, m.Mel.NumMelBins}
	if len(m.EncStem.InputShape) > 0 && !intsEqual(m.EncStem.InputShape, wantStemIn) {
		return fmt.Errorf("parakeet manifest enc_stem.input_shape %v != expected %v", m.EncStem.InputShape, wantStemIn)
	}
	wantStemOut := []int{1, m.DModel, m.TEnc}
	if len(m.EncStem.OutputShape) > 0 && !intsEqual(m.EncStem.OutputShape, wantStemOut) {
		return fmt.Errorf("parakeet manifest enc_stem.output_shape %v != expected %v", m.EncStem.OutputShape, wantStemOut)
	}

	// Validate contiguous encoder_chunks and final includes_joint_enc.
	if len(m.EncoderChunks) == 0 {
		return errors.New("parakeet manifest encoder_chunks must be non-empty")
	}
	nextLayer := 0
	for i, c := range m.EncoderChunks {
		if c.Chain == "" {
			return fmt.Errorf("parakeet manifest encoder_chunks[%d] missing chain path", i)
		}
		if c.LayerCount <= 0 {
			return fmt.Errorf("parakeet manifest encoder_chunks[%d] layer_count %d must be positive", i, c.LayerCount)
		}
		if c.LayerStart != nextLayer {
			return fmt.Errorf("parakeet manifest encoder_chunks[%d] layer_start %d != expected contiguous %d",
				i, c.LayerStart, nextLayer)
		}
		isLast := i == len(m.EncoderChunks)-1
		if c.IncludesJointEnc != isLast {
			return fmt.Errorf("parakeet manifest encoder_chunks[%d] includes_joint_enc=%v != expected %v",
				i, c.IncludesJointEnc, isLast)
		}
		if len(c.InputShapes.X) > 0 && !intsEqual(c.InputShapes.X, []int{1, m.DModel, m.TEnc}) {
			return fmt.Errorf("parakeet manifest encoder_chunks[%d].input_shapes.x %v != expected [1 %d %d]",
				i, c.InputShapes.X, m.DModel, m.TEnc)
		}
		if len(c.InputShapes.EncMask) > 0 && !intsEqual(c.InputShapes.EncMask, []int{1, 1, 1, m.TEnc}) {
			return fmt.Errorf("parakeet manifest encoder_chunks[%d].input_shapes.enc_mask %v != expected [1 1 1 %d]",
				i, c.InputShapes.EncMask, m.TEnc)
		}
		if len(c.InputShapes.ConvMask) > 0 && !intsEqual(c.InputShapes.ConvMask, []int{1, 1, m.TEnc}) {
			return fmt.Errorf("parakeet manifest encoder_chunks[%d].input_shapes.conv_mask %v != expected [1 1 %d]",
				i, c.InputShapes.ConvMask, m.TEnc)
		}
		wantOutC := m.DModel
		if isLast {
			wantOutC = m.JointHidden
		}
		if len(c.OutputShape) > 0 && !intsEqual(c.OutputShape, []int{1, wantOutC, m.TEnc}) {
			return fmt.Errorf("parakeet manifest encoder_chunks[%d].output_shape %v != expected [1 %d %d]",
				i, c.OutputShape, wantOutC, m.TEnc)
		}
		nextLayer += c.LayerCount
	}
	if nextLayer != m.EncoderLayers {
		return fmt.Errorf("parakeet manifest encoder_chunks covers %d layers, expected %d", nextLayer, m.EncoderLayers)
	}

	// Validate pred_step.
	if m.PredStep.Chain == "" {
		return errors.New("parakeet manifest missing pred_step.chain")
	}
	wantPredIn := []string{"x_t", "h0", "c0", "h1", "c1"}
	if len(m.PredStep.InputNames) > 0 && !stringsEqual(m.PredStep.InputNames, wantPredIn) {
		return fmt.Errorf("parakeet manifest pred_step.input_names %v != expected %v", m.PredStep.InputNames, wantPredIn)
	}
	wantPredOut := []string{"pred_u", "h0_out", "c0_out", "h1_out", "c1_out"}
	if len(m.PredStep.OutputNames) > 0 && !stringsEqual(m.PredStep.OutputNames, wantPredOut) {
		return fmt.Errorf("parakeet manifest pred_step.output_names %v != expected %v", m.PredStep.OutputNames, wantPredOut)
	}
	if len(m.PredStep.StateShape) > 0 && !intsEqual(m.PredStep.StateShape, []int{1, m.PredHidden, 1, 1}) {
		return fmt.Errorf("parakeet manifest pred_step.state_shape %v != expected [1 %d 1 1]", m.PredStep.StateShape, m.PredHidden)
	}
	if len(m.PredStep.PredShape) > 0 && !intsEqual(m.PredStep.PredShape, []int{1, m.JointHidden, 1, 1}) {
		return fmt.Errorf("parakeet manifest pred_step.pred_shape %v != expected [1 %d 1 1]", m.PredStep.PredShape, m.JointHidden)
	}

	// Validate joint_step.
	if m.JointStep.Chain == "" {
		return errors.New("parakeet manifest missing joint_step.chain")
	}
	wantJointIn := []string{"enc_t", "pred_u"}
	if len(m.JointStep.InputNames) > 0 && !stringsEqual(m.JointStep.InputNames, wantJointIn) {
		return fmt.Errorf("parakeet manifest joint_step.input_names %v != expected %v", m.JointStep.InputNames, wantJointIn)
	}
	if len(m.JointStep.InputShape) > 0 && !intsEqual(m.JointStep.InputShape, []int{1, m.JointHidden, 1, 1}) {
		return fmt.Errorf("parakeet manifest joint_step.input_shape %v != expected [1 %d 1 1]", m.JointStep.InputShape, m.JointHidden)
	}
	if len(m.JointStep.OutputShape) > 0 && !intsEqual(m.JointStep.OutputShape, []int{1, m.JointOutDim, 1, 1}) {
		return fmt.Errorf("parakeet manifest joint_step.output_shape %v != expected [1 %d 1 1]", m.JointStep.OutputShape, m.JointOutDim)
	}

	return nil
}

// ParseParakeetManifest parses a manifest.json payload strictly (DisallowUnknownFields,
// rejecting trailing JSON tokens), records baseDir for relative path resolution, and validates it.
func ParseParakeetManifest(data []byte, baseDir string) (*ParakeetManifest, error) {
	m := ParakeetManifest{
		MaskValue: DefaultMaskValue,
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&m); err != nil {
		return nil, fmt.Errorf("parse parakeet manifest: %w", err)
	}
	if err := dec.Decode(&struct{}{}); err != io.EOF {
		return nil, errors.New("parse parakeet manifest: trailing data after JSON object")
	}
	m.BaseDir = baseDir
	if err := m.Validate(); err != nil {
		return nil, err
	}
	return &m, nil
}

// LoadParakeetManifest reads manifest.json from modelDirOrFile (either a directory
// containing manifest.json or a direct path to a manifest JSON file).
func LoadParakeetManifest(modelDirOrFile string) (*ParakeetManifest, error) {
	if modelDirOrFile == "" {
		return nil, errors.New("model path must be non-empty")
	}
	path := modelDirOrFile
	if fi, err := os.Stat(path); err == nil && fi.IsDir() {
		path = filepath.Join(path, "manifest.json")
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read parakeet manifest %q: %w", path, err)
	}
	return ParseParakeetManifest(raw, filepath.Dir(path))
}
