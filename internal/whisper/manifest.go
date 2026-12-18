package whisper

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
	WhisperManifestVersion = 1
	DefaultMaskValue       = float32(-1000.0)
	RowAlignBytes          = 64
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

// WhisperManifest describes an exported ANE Whisper model directory (whisper.json).
type WhisperManifest struct {
	Version               int              `json:"version"`
	Arch                  string           `json:"arch"`
	ModelName             string           `json:"model_name,omitempty"`
	Target                string           `json:"target,omitempty"`
	Quant                 string           `json:"quant,omitempty"`
	EncoderQuant          string           `json:"encoder_quant,omitempty"`
	DecoderQuant          string           `json:"decoder_quant,omitempty"`
	LMHeadQuant           string           `json:"lm_head_quant,omitempty"`
	DModel                int              `json:"d_model"`
	NumMelBins            int              `json:"num_mel_bins"`
	MaxSourcePositions    int              `json:"max_source_positions"`
	MaxTargetPositions    int              `json:"max_target_positions"`
	EncoderLayers         int              `json:"encoder_layers"`
	DecoderLayers         int              `json:"decoder_layers"`
	EncoderAttentionHeads int              `json:"encoder_attention_heads"`
	DecoderAttentionHeads int              `json:"decoder_attention_heads"`
	HeadDim               int              `json:"head_dim"`
	EncoderFFNDim         int              `json:"encoder_ffn_dim,omitempty"`
	DecoderFFNDim         int              `json:"decoder_ffn_dim,omitempty"`
	VocabSize             int              `json:"vocab_size"`
	MaskValue             float32          `json:"mask_value,omitempty"`
	LNPrescale            float32          `json:"ln_prescale,omitempty"`
	DecoderLNPrescale     float32          `json:"decoder_ln_prescale,omitempty"`
	DecoderStartTokenID   int32            `json:"decoder_start_token_id"`
	BOSTokenID            int32            `json:"bos_token_id"`
	EOSTokenID            int32            `json:"eos_token_id"`
	EmbedPath             string           `json:"embed_path"`
	DecPosEmbedPath       string           `json:"dec_pos_embed_path"`
	EncPosEmbedPath       string           `json:"enc_pos_embed_path"`
	TokenizerPath         string           `json:"tokenizer_path"`
	GenerationConfigPath  string           `json:"generation_config_path,omitempty"`
	EncoderStemChain      string           `json:"encoder_stem_chain"`
	EncoderChunks         []LayerChunkRef  `json:"encoder_chunks"`
	CrossKVChain          string           `json:"cross_kv_chain"`
	DecoderChunks         []LayerChunkRef  `json:"decoder_chunks"`
	FinalNormChain        string           `json:"final_norm_chain"`
	LMHeadChunks          []LmHeadChunkRef `json:"lm_head_chunks"`
	BaseDir               string           `json:"-"`
}

// GenerationConfig holds optional Whisper decoding metadata from generation_config.json.
type GenerationConfig struct {
	IsMultilingual      *bool            `json:"is_multilingual,omitempty"`
	LangToID            map[string]int32 `json:"lang_to_id,omitempty"`
	TaskToID            map[string]int32 `json:"task_to_id,omitempty"`
	NoTimestampsTokenID *int32           `json:"no_timestamps_token_id,omitempty"`
	SuppressTokens      []int32          `json:"suppress_tokens,omitempty"`
	BeginSuppressTokens []int32          `json:"begin_suppress_tokens,omitempty"`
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
func (m *WhisperManifest) EffectiveMaskValue() float32 {
	if m == nil || m.MaskValue == 0 {
		return DefaultMaskValue
	}
	return m.MaskValue
}

// ResolvePath resolves p against m.BaseDir when p is relative.
func (m *WhisperManifest) ResolvePath(p string) string {
	if p == "" || filepath.IsAbs(p) || m == nil || m.BaseDir == "" {
		return p
	}
	return filepath.Join(m.BaseDir, p)
}

// Validate checks all WhisperManifest fields, invariants, and contiguous chunk coverage.
func (m *WhisperManifest) Validate() error {
	if m == nil {
		return errors.New("nil WhisperManifest")
	}
	if m.Version != WhisperManifestVersion {
		return fmt.Errorf("whisper manifest version %d unsupported (expected %d)", m.Version, WhisperManifestVersion)
	}
	if m.Arch != "whisper" {
		return fmt.Errorf("whisper manifest arch %q unsupported (expected \"whisper\")", m.Arch)
	}
	if m.DModel <= 0 {
		return fmt.Errorf("whisper manifest d_model %d must be positive", m.DModel)
	}
	if m.NumMelBins <= 0 {
		return fmt.Errorf("whisper manifest num_mel_bins %d must be positive", m.NumMelBins)
	}
	if m.MaxSourcePositions <= 0 {
		return fmt.Errorf("whisper manifest max_source_positions %d must be positive", m.MaxSourcePositions)
	}
	if m.MaxTargetPositions < 2 {
		return fmt.Errorf("whisper manifest max_target_positions %d must be >= 2", m.MaxTargetPositions)
	}
	if m.EncoderLayers <= 0 {
		return fmt.Errorf("whisper manifest encoder_layers %d must be positive", m.EncoderLayers)
	}
	if m.DecoderLayers <= 0 {
		return fmt.Errorf("whisper manifest decoder_layers %d must be positive", m.DecoderLayers)
	}
	if m.EncoderAttentionHeads <= 0 {
		return fmt.Errorf("whisper manifest encoder_attention_heads %d must be positive", m.EncoderAttentionHeads)
	}
	if m.DecoderAttentionHeads <= 0 {
		return fmt.Errorf("whisper manifest decoder_attention_heads %d must be positive", m.DecoderAttentionHeads)
	}
	if m.HeadDim <= 0 {
		return fmt.Errorf("whisper manifest head_dim %d must be positive", m.HeadDim)
	}
	if m.EncoderAttentionHeads*m.HeadDim != m.DModel {
		return fmt.Errorf("whisper manifest encoder_attention_heads (%d) * head_dim (%d) != d_model (%d)",
			m.EncoderAttentionHeads, m.HeadDim, m.DModel)
	}
	if m.DecoderAttentionHeads*m.HeadDim != m.DModel {
		return fmt.Errorf("whisper manifest decoder_attention_heads (%d) * head_dim (%d) != d_model (%d)",
			m.DecoderAttentionHeads, m.HeadDim, m.DModel)
	}
	if m.VocabSize <= 0 {
		return fmt.Errorf("whisper manifest vocab_size %d must be positive", m.VocabSize)
	}
	mv := m.MaskValue
	if math.IsNaN(float64(mv)) || math.IsInf(float64(mv), 0) || mv > 0 {
		return fmt.Errorf("whisper manifest mask_value %v must be finite and <= 0", mv)
	}
	effMV := m.EffectiveMaskValue()
	if !fp16.IsFinite(fp16.FromFloat32(effMV)) {
		return fmt.Errorf("whisper manifest mask_value %v overflows IEEE-754 binary16", effMV)
	}
	if math.IsNaN(float64(m.LNPrescale)) || math.IsInf(float64(m.LNPrescale), 0) || m.LNPrescale < 0 {
		return fmt.Errorf("whisper manifest ln_prescale %v must be finite and >= 0", m.LNPrescale)
	}
	if math.IsNaN(float64(m.DecoderLNPrescale)) || math.IsInf(float64(m.DecoderLNPrescale), 0) || m.DecoderLNPrescale < 0 {
		return fmt.Errorf("whisper manifest decoder_ln_prescale %v must be finite and >= 0", m.DecoderLNPrescale)
	}
	if m.DecoderStartTokenID < 0 || int(m.DecoderStartTokenID) >= m.VocabSize {
		return fmt.Errorf("whisper manifest decoder_start_token_id %d out of range [0, %d)", m.DecoderStartTokenID, m.VocabSize)
	}
	if m.BOSTokenID < 0 || int(m.BOSTokenID) >= m.VocabSize {
		return fmt.Errorf("whisper manifest bos_token_id %d out of range [0, %d)", m.BOSTokenID, m.VocabSize)
	}
	if m.EOSTokenID < 0 || int(m.EOSTokenID) >= m.VocabSize {
		return fmt.Errorf("whisper manifest eos_token_id %d out of range [0, %d)", m.EOSTokenID, m.VocabSize)
	}
	if m.EmbedPath == "" {
		return errors.New("whisper manifest missing embed_path")
	}
	if m.DecPosEmbedPath == "" {
		return errors.New("whisper manifest missing dec_pos_embed_path")
	}
	if m.EncPosEmbedPath == "" {
		return errors.New("whisper manifest missing enc_pos_embed_path")
	}
	if m.TokenizerPath == "" {
		return errors.New("whisper manifest missing tokenizer_path")
	}
	if m.EncoderStemChain == "" {
		return errors.New("whisper manifest missing encoder_stem_chain")
	}
	if m.CrossKVChain == "" {
		return errors.New("whisper manifest missing cross_kv_chain")
	}
	if m.FinalNormChain == "" {
		return errors.New("whisper manifest missing final_norm_chain")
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
		return fmt.Errorf("whisper manifest %s must be non-empty", field)
	}
	nextLayer := 0
	for i, c := range chunks {
		if c.Chain == "" {
			return fmt.Errorf("whisper manifest %s[%d] missing chain path", field, i)
		}
		if c.LayerCount <= 0 {
			return fmt.Errorf("whisper manifest %s[%d] layer_count %d must be positive", field, i, c.LayerCount)
		}
		if c.LayerStart != nextLayer {
			return fmt.Errorf("whisper manifest %s[%d] layer_start %d != expected contiguous %d", field, i, c.LayerStart, nextLayer)
		}
		nextLayer += c.LayerCount
	}
	if nextLayer != numLayers {
		return fmt.Errorf("whisper manifest %s covers %d layers, expected %d", field, nextLayer, numLayers)
	}
	return nil
}

func validateLMHeadChunks(chunks []LmHeadChunkRef, vocabSize int) error {
	if len(chunks) == 0 {
		return errors.New("whisper manifest lm_head_chunks must be non-empty")
	}
	nextVocab := 0
	for i, c := range chunks {
		if c.Chain == "" {
			return fmt.Errorf("whisper manifest lm_head_chunks[%d] missing chain path", i)
		}
		if c.VocabCount <= 0 {
			return fmt.Errorf("whisper manifest lm_head_chunks[%d] vocab_count %d must be positive", i, c.VocabCount)
		}
		if c.VocabStart != nextVocab {
			return fmt.Errorf("whisper manifest lm_head_chunks[%d] vocab_start %d != expected contiguous %d", i, c.VocabStart, nextVocab)
		}
		nextVocab += c.VocabCount
	}
	if nextVocab != vocabSize {
		return fmt.Errorf("whisper manifest lm_head_chunks covers %d vocab entries, expected vocab_size=%d", nextVocab, vocabSize)
	}
	return nil
}

// ParseWhisperManifest parses a whisper.json payload strictly (DisallowUnknownFields),
// applies defaults, records baseDir for relative path resolution, and validates it.
func ParseWhisperManifest(data []byte, baseDir string) (*WhisperManifest, error) {
	m := WhisperManifest{
		MaskValue: DefaultMaskValue,
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&m); err != nil {
		return nil, fmt.Errorf("parse whisper manifest: %w", err)
	}
	if err := dec.Decode(&struct{}{}); err != io.EOF {
		return nil, errors.New("parse whisper manifest: trailing data after JSON object")
	}
	m.BaseDir = baseDir
	if err := m.Validate(); err != nil {
		return nil, err
	}
	return &m, nil
}

// LoadWhisperManifest reads whisper.json from modelDirOrFile (either a directory containing
// whisper.json or a direct path to a manifest JSON file).
func LoadWhisperManifest(modelDirOrFile string) (*WhisperManifest, error) {
	if modelDirOrFile == "" {
		return nil, errors.New("model path must be non-empty")
	}
	path := modelDirOrFile
	if fi, err := os.Stat(path); err == nil && fi.IsDir() {
		path = filepath.Join(path, "whisper.json")
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read whisper manifest %q: %w", path, err)
	}
	return ParseWhisperManifest(raw, filepath.Dir(path))
}

// LoadOptionalGenerationConfig reads generation_config.json from the manifest directory if present.
// Returns (nil, nil) if no generation_config_path is configured and the default file does not exist.
func LoadOptionalGenerationConfig(m *WhisperManifest) (*GenerationConfig, error) {
	if m == nil {
		return nil, nil
	}
	explicit := m.GenerationConfigPath != ""
	rel := m.GenerationConfigPath
	if rel == "" {
		rel = "generation_config.json"
	}
	path := m.ResolvePath(rel)
	raw, err := os.ReadFile(path)
	if err != nil {
		if !explicit && errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, fmt.Errorf("read generation config %q: %w", path, err)
	}
	var gc GenerationConfig
	if err := json.Unmarshal(raw, &gc); err != nil {
		return nil, fmt.Errorf("parse generation config %q: %w", path, err)
	}
	return &gc, nil
}
