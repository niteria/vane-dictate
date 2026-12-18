package moonshine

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
	MoonshineManifestVersion = 1
	DefaultMaskValue         = float32(-1000.0)
	RowAlignBytes            = 64
)

// LayerChunkRef locates one compiled ANE chain covering a contiguous range of layers.
type LayerChunkRef struct {
	Chain      string `json:"chain"`
	LayerStart int    `json:"layer_start"`
	LayerCount int    `json:"layer_count"`
}

// LmHeadChunkRef locates one compiled ANE chain covering a contiguous range of vocabulary logits.
type LmHeadChunkRef struct {
	Chain      string `json:"chain"`
	VocabStart int    `json:"vocab_start"`
	VocabCount int    `json:"vocab_count"`
}

// MoonshineManifest describes an exported ANE Moonshine model directory (manifest.json).
type MoonshineManifest struct {
	Version             int              `json:"version"`
	ModelType           string           `json:"model_type"`
	ModelName           string           `json:"model_name,omitempty"`
	Target              string           `json:"target,omitempty"`
	DType               string           `json:"dtype,omitempty"`
	DModel              int              `json:"d_model"`
	IntermediateSize    int              `json:"intermediate_size,omitempty"`
	NumHeads            int              `json:"num_heads"`
	HeadDim             int              `json:"head_dim"`
	RotaryDim           int              `json:"rotary_dim"`
	RawRotaryDim        int              `json:"raw_rotary_dim"`
	PartialRotaryFactor float64          `json:"partial_rotary_factor,omitempty"`
	RopeTheta           float64          `json:"rope_theta"`
	RopeLayout          string           `json:"rope_layout,omitempty"`
	EncoderLayers       int              `json:"encoder_layers"`
	DecoderLayers       int              `json:"decoder_layers"`
	VocabSize           int              `json:"vocab_size"`
	SampleRate          int              `json:"sample_rate"`
	MaxSecs             float64          `json:"max_secs"`
	MaxSamples          int              `json:"max_samples"`
	T1Frames            int              `json:"t1_frames"`
	T2Frames            int              `json:"t2_frames"`
	SEnc                int              `json:"s_enc"`
	MaxDecLen           int              `json:"max_dec_len"`
	BOSID               int32            `json:"bos_id"`
	EOSID               int32            `json:"eos_id"`
	PadID               int32            `json:"pad_id"`
	DecoderStartTokenID int32            `json:"decoder_start_token_id"`
	Conv1Kernel         int              `json:"conv1_kernel"`
	Conv1Stride         int              `json:"conv1_stride"`
	Conv2Kernel         int              `json:"conv2_kernel"`
	Conv2Stride         int              `json:"conv2_stride"`
	Conv3Kernel         int              `json:"conv3_kernel"`
	Conv3Stride         int              `json:"conv3_stride"`
	LNEps               float64          `json:"ln_eps,omitempty"`
	GNEps               float64          `json:"gn_eps,omitempty"`
	LNPrescale          float32          `json:"ln_prescale,omitempty"`
	MaskValue           float32          `json:"mask_value,omitempty"`
	EmbedPath           string           `json:"embed_path"`
	TokenizerPath       string           `json:"tokenizer_path"`
	EncoderStemChain    string           `json:"encoder_stem_chain"`
	EncoderChunks       []LayerChunkRef  `json:"encoder_chunks"`
	CrossKVChain        string           `json:"cross_kv_chain"`
	DecoderChunks       []LayerChunkRef  `json:"decoder_chunks"`
	FinalNormChain      string           `json:"final_norm_chain"`
	LMHeadChunks        []LmHeadChunkRef `json:"lm_head_chunks"`
	BaseDir             string           `json:"-"`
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
func (m *MoonshineManifest) EffectiveMaskValue() float32 {
	if m == nil || m.MaskValue == 0 {
		return DefaultMaskValue
	}
	return m.MaskValue
}

// ResolvePath resolves p against m.BaseDir when p is relative.
func (m *MoonshineManifest) ResolvePath(p string) string {
	if p == "" || filepath.IsAbs(p) || m == nil || m.BaseDir == "" {
		return p
	}
	return filepath.Join(m.BaseDir, p)
}

// Validate checks all MoonshineManifest fields, invariants, stem geometry, and contiguous chunk coverage.
func (m *MoonshineManifest) Validate() error {
	if m == nil {
		return errors.New("nil MoonshineManifest")
	}
	if m.Version != MoonshineManifestVersion {
		return fmt.Errorf("moonshine manifest version %d unsupported (expected %d)", m.Version, MoonshineManifestVersion)
	}
	if m.ModelType != "moonshine" {
		return fmt.Errorf("moonshine manifest model_type %q unsupported (expected \"moonshine\")", m.ModelType)
	}
	if m.DType != "" && m.DType != "fp16" {
		return fmt.Errorf("moonshine manifest dtype %q unsupported (expected \"fp16\")", m.DType)
	}
	if m.RopeLayout != "" && m.RopeLayout != "half_split_prepermuted" {
		return fmt.Errorf("moonshine manifest rope_layout %q unsupported (expected \"half_split_prepermuted\")", m.RopeLayout)
	}
	if m.DModel <= 0 {
		return fmt.Errorf("moonshine manifest d_model %d must be positive", m.DModel)
	}
	if m.NumHeads <= 0 {
		return fmt.Errorf("moonshine manifest num_heads %d must be positive", m.NumHeads)
	}
	if m.HeadDim <= 0 {
		return fmt.Errorf("moonshine manifest head_dim %d must be positive", m.HeadDim)
	}
	if m.NumHeads*m.HeadDim != m.DModel {
		return fmt.Errorf("moonshine manifest num_heads (%d) * head_dim (%d) != d_model (%d)",
			m.NumHeads, m.HeadDim, m.DModel)
	}
	if m.RotaryDim <= 0 || m.RotaryDim%2 != 0 || m.RotaryDim > m.HeadDim {
		return fmt.Errorf("moonshine manifest rotary_dim %d must be positive, even, and <= head_dim (%d)", m.RotaryDim, m.HeadDim)
	}
	if m.RawRotaryDim <= 0 || (m.RawRotaryDim+1)/2 != m.RotaryDim/2 {
		return fmt.Errorf("moonshine manifest raw_rotary_dim %d incompatible with rotary_dim %d", m.RawRotaryDim, m.RotaryDim)
	}
	if math.IsNaN(m.RopeTheta) || math.IsInf(m.RopeTheta, 0) || m.RopeTheta <= 0 {
		return fmt.Errorf("moonshine manifest rope_theta %v must be finite and positive", m.RopeTheta)
	}
	if m.EncoderLayers <= 0 {
		return fmt.Errorf("moonshine manifest encoder_layers %d must be positive", m.EncoderLayers)
	}
	if m.DecoderLayers <= 0 {
		return fmt.Errorf("moonshine manifest decoder_layers %d must be positive", m.DecoderLayers)
	}
	if m.VocabSize <= 0 {
		return fmt.Errorf("moonshine manifest vocab_size %d must be positive", m.VocabSize)
	}
	if m.SampleRate <= 0 {
		return fmt.Errorf("moonshine manifest sample_rate %d must be positive", m.SampleRate)
	}
	if math.IsNaN(m.MaxSecs) || math.IsInf(m.MaxSecs, 0) || m.MaxSecs <= 0 {
		return fmt.Errorf("moonshine manifest max_secs %v must be finite and positive", m.MaxSecs)
	}
	if m.Conv1Kernel <= 0 || m.Conv1Stride <= 0 {
		return fmt.Errorf("moonshine manifest conv1 kernel/stride (%d/%d) must be positive", m.Conv1Kernel, m.Conv1Stride)
	}
	if m.Conv2Kernel <= 0 || m.Conv2Stride <= 0 {
		return fmt.Errorf("moonshine manifest conv2 kernel/stride (%d/%d) must be positive", m.Conv2Kernel, m.Conv2Stride)
	}
	if m.Conv3Kernel <= 0 || m.Conv3Stride <= 0 {
		return fmt.Errorf("moonshine manifest conv3 kernel/stride (%d/%d) must be positive", m.Conv3Kernel, m.Conv3Stride)
	}
	if m.MaxSamples < m.Conv1Kernel {
		return fmt.Errorf("moonshine manifest max_samples %d < conv1_kernel %d", m.MaxSamples, m.Conv1Kernel)
	}
	wantT1 := (m.MaxSamples-m.Conv1Kernel)/m.Conv1Stride + 1
	if m.T1Frames != wantT1 || m.T1Frames < m.Conv2Kernel {
		return fmt.Errorf("moonshine manifest t1_frames %d != expected %d (conv2_kernel=%d)", m.T1Frames, wantT1, m.Conv2Kernel)
	}
	wantT2 := (m.T1Frames-m.Conv2Kernel)/m.Conv2Stride + 1
	if m.T2Frames != wantT2 || m.T2Frames < m.Conv3Kernel {
		return fmt.Errorf("moonshine manifest t2_frames %d != expected %d (conv3_kernel=%d)", m.T2Frames, wantT2, m.Conv3Kernel)
	}
	wantSEnc := (m.T2Frames-m.Conv3Kernel)/m.Conv3Stride + 1
	if m.SEnc != wantSEnc || m.SEnc <= 0 {
		return fmt.Errorf("moonshine manifest s_enc %d != expected %d", m.SEnc, wantSEnc)
	}
	if m.MaxDecLen < 2 {
		return fmt.Errorf("moonshine manifest max_dec_len %d must be >= 2", m.MaxDecLen)
	}
	mv := m.MaskValue
	if math.IsNaN(float64(mv)) || math.IsInf(float64(mv), 0) || mv > 0 {
		return fmt.Errorf("moonshine manifest mask_value %v must be finite and <= 0", mv)
	}
	effMV := m.EffectiveMaskValue()
	if !fp16.IsFinite(fp16.FromFloat32(effMV)) {
		return fmt.Errorf("moonshine manifest mask_value %v overflows IEEE-754 binary16", effMV)
	}
	if m.BOSID < 0 || int(m.BOSID) >= m.VocabSize {
		return fmt.Errorf("moonshine manifest bos_id %d out of range [0, %d)", m.BOSID, m.VocabSize)
	}
	if m.EOSID < 0 || int(m.EOSID) >= m.VocabSize {
		return fmt.Errorf("moonshine manifest eos_id %d out of range [0, %d)", m.EOSID, m.VocabSize)
	}
	if m.PadID < 0 || int(m.PadID) >= m.VocabSize {
		return fmt.Errorf("moonshine manifest pad_id %d out of range [0, %d)", m.PadID, m.VocabSize)
	}
	if m.DecoderStartTokenID < 0 || int(m.DecoderStartTokenID) >= m.VocabSize {
		return fmt.Errorf("moonshine manifest decoder_start_token_id %d out of range [0, %d)", m.DecoderStartTokenID, m.VocabSize)
	}
	if m.EmbedPath == "" {
		return errors.New("moonshine manifest missing embed_path")
	}
	if m.TokenizerPath == "" {
		return errors.New("moonshine manifest missing tokenizer_path")
	}
	if m.EncoderStemChain == "" {
		return errors.New("moonshine manifest missing encoder_stem_chain")
	}
	if m.CrossKVChain == "" {
		return errors.New("moonshine manifest missing cross_kv_chain")
	}
	if m.FinalNormChain == "" {
		return errors.New("moonshine manifest missing final_norm_chain")
	}
	if err := validateLayerChunks("encoder_chunks", m.EncoderChunks, m.EncoderLayers); err != nil {
		return err
	}
	if err := validateLayerChunks("decoder_chunks", m.DecoderChunks, m.DecoderLayers); err != nil {
		return err
	}
	if err := validateLMHeadChunks(m.LMHeadChunks, m.VocabSize); err != nil {
		return err
	}
	return nil
}

func validateLayerChunks(field string, chunks []LayerChunkRef, numLayers int) error {
	if len(chunks) == 0 {
		return fmt.Errorf("moonshine manifest %s must be non-empty", field)
	}
	nextLayer := 0
	for i, c := range chunks {
		if c.Chain == "" {
			return fmt.Errorf("moonshine manifest %s[%d] missing chain path", field, i)
		}
		if c.LayerCount <= 0 {
			return fmt.Errorf("moonshine manifest %s[%d] layer_count %d must be positive", field, i, c.LayerCount)
		}
		if c.LayerStart != nextLayer {
			return fmt.Errorf("moonshine manifest %s[%d] layer_start %d != expected contiguous %d", field, i, c.LayerStart, nextLayer)
		}
		nextLayer += c.LayerCount
	}
	if nextLayer != numLayers {
		return fmt.Errorf("moonshine manifest %s covers %d layers, expected %d", field, nextLayer, numLayers)
	}
	return nil
}

func validateLMHeadChunks(chunks []LmHeadChunkRef, vocabSize int) error {
	if len(chunks) == 0 {
		return errors.New("moonshine manifest lm_head_chunks must be non-empty")
	}
	nextVocab := 0
	for i, c := range chunks {
		if c.Chain == "" {
			return fmt.Errorf("moonshine manifest lm_head_chunks[%d] missing chain path", i)
		}
		if c.VocabCount <= 0 {
			return fmt.Errorf("moonshine manifest lm_head_chunks[%d] vocab_count %d must be positive", i, c.VocabCount)
		}
		if c.VocabStart != nextVocab {
			return fmt.Errorf("moonshine manifest lm_head_chunks[%d] vocab_start %d != expected contiguous %d", i, c.VocabStart, nextVocab)
		}
		nextVocab += c.VocabCount
	}
	if nextVocab != vocabSize {
		return fmt.Errorf("moonshine manifest lm_head_chunks covers %d vocab entries, expected vocab_size=%d", nextVocab, vocabSize)
	}
	return nil
}

// ParseMoonshineManifest parses a manifest.json payload strictly (DisallowUnknownFields),
// applies defaults, records baseDir for relative path resolution, and validates it.
func ParseMoonshineManifest(data []byte, baseDir string) (*MoonshineManifest, error) {
	m := MoonshineManifest{
		MaskValue: DefaultMaskValue,
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&m); err != nil {
		return nil, fmt.Errorf("parse moonshine manifest: %w", err)
	}
	if err := dec.Decode(&struct{}{}); err != io.EOF {
		return nil, errors.New("parse moonshine manifest: trailing data after JSON object")
	}
	m.BaseDir = baseDir
	if err := m.Validate(); err != nil {
		return nil, err
	}
	return &m, nil
}

// LoadMoonshineManifest reads manifest.json from modelDirOrFile (either a directory containing
// manifest.json or a direct path to a manifest JSON file).
func LoadMoonshineManifest(modelDirOrFile string) (*MoonshineManifest, error) {
	if modelDirOrFile == "" {
		return nil, errors.New("model path must be non-empty")
	}
	path := modelDirOrFile
	if fi, err := os.Stat(path); err == nil && fi.IsDir() {
		path = filepath.Join(path, "manifest.json")
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read moonshine manifest %q: %w", path, err)
	}
	return ParseMoonshineManifest(raw, filepath.Dir(path))
}
