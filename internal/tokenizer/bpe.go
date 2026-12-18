// Package tokenizer implements a zero-dependency pure-Go HuggingFace BPE tokenizer
// supporting both Byte-Level BPE (SmolLM2, Qwen2.5, Llama-3, GPT-2, Whisper) and
// SentencePiece BPE with byte fallback (Moonshine, Llama-2) tokenizer.json files.
package tokenizer

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"
)

// AddedToken describes an added (special or non-special) token from tokenizer.json.
type AddedToken struct {
	ID         int32
	Content    string
	SingleWord bool
	LStrip     bool
	RStrip     bool
	Normalized bool
	Special    bool
}

type mergePair struct {
	a string
	b string
}

type normalizerKind uint8

const (
	normNFC normalizerKind = iota
	normPrepend
	normReplace
)

type normalizerOp struct {
	kind    normalizerKind
	pattern string
	content string
}

type replaceRule struct {
	old string
	new string
}

type stripRule struct {
	content string
	start   int
	stop    int
}

type decoderConfig struct {
	explicit     bool
	byteLevel    bool
	byteFallback bool
	fuse         bool
	replaces     []replaceRule
	stripPerTok  []stripRule
	stripStream  []stripRule
}

type preTokConfig struct {
	explicit                    bool
	byteLevel                   bool
	useRegex                    bool
	addPrefixSpace              bool
	caseInsensitiveContractions bool
	prefixNonCRLFLetterNum      bool
	digitAllowSpace             bool
	digitMaxRun                 int // 0 = unlimited (\p{N}+), 1 = single digit (\p{N}), 3 = \p{N}{1,3}
	punctTrailingNewlines       bool
	newlineBranch               bool
	isolateDigitsBefore         bool
	isolateDigitsAfter          bool
	isolateDigitMaxRun          int // 0 = contiguous run, 1 = individual digits, 3 = 1..3 digit runs
	metaspace                   bool
	metaspaceReplacement        string
	metaspacePrepend            string // "always", "first", "never"
}

// Tokenizer is an immutable, concurrency-safe BPE tokenizer supporting both
// Byte-Level BPE and SentencePiece BPE with byte fallback.
type Tokenizer struct {
	vocab            map[string]int32
	idToToken        map[int32]string
	merges           map[mergePair]int
	addedByID        map[int32]AddedToken
	addedByContent   map[string]AddedToken
	addedByFirstByte [256][]AddedToken
	hasAddedTokens   bool
	unkID            int32
	hasUnk           bool
	fuseUnk          bool
	byteFallback     bool
	byteLevel        bool
	normalizerNFC    bool
	normalizers      []normalizerOp
	preTok           preTokConfig
	dec              decoderConfig
	vocabSize        int
}

var (
	byteToUnicodeStr [256]string
	unicodeToByte    map[rune]byte
	byteFallbackStr  [256]string
)

func init() {
	unicodeToByte = make(map[rune]byte, 256)
	var direct [256]bool
	for b := 33; b <= 126; b++ {
		direct[b] = true
	}
	for b := 161; b <= 172; b++ {
		direct[b] = true
	}
	for b := 174; b <= 255; b++ {
		direct[b] = true
	}
	nextExtra := rune(256)
	const hexDigits = "0123456789ABCDEF"
	for b := 0; b < 256; b++ {
		var r rune
		if direct[b] {
			r = rune(b)
		} else {
			r = nextExtra
			nextExtra++
		}
		byteToUnicodeStr[b] = string(r)
		unicodeToByte[r] = byte(b)
		byteFallbackStr[b] = string([]byte{'<', '0', 'x', hexDigits[b>>4], hexDigits[b&0x0F], '>'})
	}
}

type tokenizerFileJSON struct {
	AddedTokens  []addedTokenJSON `json:"added_tokens"`
	Normalizer   json.RawMessage  `json:"normalizer"`
	PreTokenizer json.RawMessage  `json:"pre_tokenizer"`
	Decoder      json.RawMessage  `json:"decoder"`
	Model        *bpeModelJSON    `json:"model"`
}

type stringOrRegexPatternJSON struct {
	String *string `json:"String"`
	Regex  *string `json:"Regex"`
}

type normalizerNodeJSON struct {
	Type        string                    `json:"type"`
	Normalizers []json.RawMessage         `json:"normalizers"`
	Prepend     string                    `json:"prepend"`
	Pattern     *stringOrRegexPatternJSON `json:"pattern"`
	Content     string                    `json:"content"`
}

type addedTokenJSON struct {
	ID         int32  `json:"id"`
	Content    string `json:"content"`
	SingleWord bool   `json:"single_word"`
	LStrip     bool   `json:"lstrip"`
	RStrip     bool   `json:"rstrip"`
	Normalized bool   `json:"normalized"`
	Special    bool   `json:"special"`
}

type bpeModelJSON struct {
	Type         string            `json:"type"`
	UnkToken     *string           `json:"unk_token"`
	FuseUnk      *bool             `json:"fuse_unk"`
	ByteFallback *bool             `json:"byte_fallback"`
	Vocab        map[string]int32  `json:"vocab"`
	Merges       []json.RawMessage `json:"merges"`
}

type preTokNodeJSON struct {
	Type             string            `json:"type"`
	Pretokenizers    []json.RawMessage `json:"pretokenizers"`
	AddPrefixSpace   *bool             `json:"add_prefix_space"`
	UseRegex         *bool             `json:"use_regex"`
	IndividualDigits *bool             `json:"individual_digits"`
	Pattern          *splitPatternJSON `json:"pattern"`
	Replacement      *string           `json:"replacement"`
	PrependScheme    *string           `json:"prepend_scheme"`
}

type decoderNodeJSON struct {
	Type           string                    `json:"type"`
	Decoders       []json.RawMessage         `json:"decoders"`
	Pattern        *stringOrRegexPatternJSON `json:"pattern"`
	Content        string                    `json:"content"`
	Start          int                       `json:"start"`
	Stop           int                       `json:"stop"`
	Replacement    *string                   `json:"replacement"`
	PrependScheme  *string                   `json:"prepend_scheme"`
	AddPrefixSpace *bool                     `json:"add_prefix_space"`
}

type splitPatternJSON struct {
	Regex string `json:"Regex"`
}

// Load reads and parses a HuggingFace tokenizer.json file from disk.
func Load(path string) (*Tokenizer, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read tokenizer %q: %w", path, err)
	}
	tok, err := Parse(raw)
	if err != nil {
		return nil, fmt.Errorf("parse tokenizer %q: %w", path, err)
	}
	return tok, nil
}

// Parse parses a HuggingFace Byte-Level BPE tokenizer.json payload.
func Parse(data []byte) (*Tokenizer, error) {
	if len(bytes.TrimSpace(data)) == 0 {
		return nil, errors.New("empty tokenizer JSON")
	}
	var doc tokenizerFileJSON
	if err := json.Unmarshal(data, &doc); err != nil {
		return nil, fmt.Errorf("decode tokenizer JSON: %w", err)
	}
	if doc.Model == nil {
		return nil, errors.New("tokenizer JSON missing model section")
	}
	if doc.Model.Type != "BPE" {
		return nil, fmt.Errorf("unsupported tokenizer model type %q (expected \"BPE\")", doc.Model.Type)
	}
	if len(doc.Model.Vocab) == 0 {
		return nil, errors.New("tokenizer model vocab must be non-empty")
	}

	vocab := make(map[string]int32, len(doc.Model.Vocab))
	idToToken := make(map[int32]string, len(doc.Model.Vocab)+len(doc.AddedTokens))
	maxID := int32(-1)
	for tok, id := range doc.Model.Vocab {
		if id < 0 {
			return nil, fmt.Errorf("vocab token %q has negative id %d", tok, id)
		}
		vocab[tok] = id
		idToToken[id] = tok
		if id > maxID {
			maxID = id
		}
	}

	merges := make(map[mergePair]int, len(doc.Model.Merges))
	for rank, rawEntry := range doc.Model.Merges {
		a, b, err := parseMergeEntry(rawEntry)
		if err != nil {
			return nil, fmt.Errorf("merges[%d]: %w", rank, err)
		}
		pair := mergePair{a: a, b: b}
		if _, exists := merges[pair]; !exists {
			merges[pair] = rank
		}
	}

	addedByID := make(map[int32]AddedToken, len(doc.AddedTokens))
	addedByContent := make(map[string]AddedToken, len(doc.AddedTokens))
	var addedList []AddedToken
	for i, at := range doc.AddedTokens {
		if at.ID < 0 {
			return nil, fmt.Errorf("added_tokens[%d] (%q) has negative id %d", i, at.Content, at.ID)
		}
		if at.Content == "" {
			return nil, fmt.Errorf("added_tokens[%d] has empty content", i)
		}
		entry := AddedToken{
			ID:         at.ID,
			Content:    at.Content,
			SingleWord: at.SingleWord,
			LStrip:     at.LStrip,
			RStrip:     at.RStrip,
			Normalized: at.Normalized,
			Special:    at.Special,
		}
		addedByID[at.ID] = entry
		addedByContent[at.Content] = entry
		idToToken[at.ID] = at.Content
		if at.ID > maxID {
			maxID = at.ID
		}
		addedList = append(addedList, entry)
	}

	// Sort added tokens by descending byte length so scanning always picks the longest match.
	sort.Slice(addedList, func(i, j int) bool {
		if len(addedList[i].Content) != len(addedList[j].Content) {
			return len(addedList[i].Content) > len(addedList[j].Content)
		}
		return addedList[i].Content < addedList[j].Content
	})

	var byFirstByte [256][]AddedToken
	for _, entry := range addedList {
		fb := entry.Content[0]
		byFirstByte[fb] = append(byFirstByte[fb], entry)
	}

	normalizers, normalizerNFC, err := parseNormalizer(doc.Normalizer)
	if err != nil {
		return nil, fmt.Errorf("normalizer: %w", err)
	}

	preTok, err := parsePreTokenizer(doc.PreTokenizer)
	if err != nil {
		return nil, fmt.Errorf("pre_tokenizer: %w", err)
	}

	dec, err := parseDecoder(doc.Decoder)
	if err != nil {
		return nil, fmt.Errorf("decoder: %w", err)
	}

	byteFallback := doc.Model.ByteFallback != nil && *doc.Model.ByteFallback
	fuseUnk := doc.Model.FuseUnk != nil && *doc.Model.FuseUnk

	hasSPNormalizer := false
	for _, op := range normalizers {
		if op.kind == normPrepend || op.kind == normReplace {
			hasSPNormalizer = true
			break
		}
	}
	hasSPDecoder := dec.byteFallback || dec.fuse || len(dec.replaces) > 0 || len(dec.stripPerTok) > 0 || len(dec.stripStream) > 0

	byteLevel := true
	if preTok.byteLevel || dec.byteLevel {
		byteLevel = true
	} else if preTok.metaspace || hasSPDecoder || byteFallback || hasSPNormalizer {
		byteLevel = false
	}
	if !byteLevel && !preTok.explicit {
		preTok.useRegex = false
	}
	if byteLevel && !dec.explicit {
		dec.byteLevel = true
	}

	t := &Tokenizer{
		vocab:            vocab,
		idToToken:        idToToken,
		merges:           merges,
		addedByID:        addedByID,
		addedByContent:   addedByContent,
		addedByFirstByte: byFirstByte,
		hasAddedTokens:   len(addedList) > 0,
		fuseUnk:          fuseUnk,
		byteFallback:     byteFallback,
		byteLevel:        byteLevel,
		normalizerNFC:    normalizerNFC,
		normalizers:      normalizers,
		preTok:           preTok,
		dec:              dec,
		vocabSize:        int(maxID) + 1,
	}

	if doc.Model.UnkToken != nil && *doc.Model.UnkToken != "" {
		if id, ok := t.TokenToID(*doc.Model.UnkToken); ok {
			t.unkID = id
			t.hasUnk = true
		}
	}

	return t, nil
}

func parseMergeEntry(raw json.RawMessage) (string, string, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return "", "", errors.New("empty merge entry")
	}
	switch trimmed[0] {
	case '"':
		var s string
		if err := json.Unmarshal(trimmed, &s); err != nil {
			return "", "", fmt.Errorf("invalid string merge entry: %w", err)
		}
		sp := strings.IndexByte(s, ' ')
		if sp <= 0 || sp >= len(s)-1 {
			return "", "", fmt.Errorf("invalid merge string %q (expected \"a b\")", s)
		}
		if strings.IndexByte(s[sp+1:], ' ') != -1 {
			return "", "", fmt.Errorf("invalid merge string %q (multiple spaces)", s)
		}
		return s[:sp], s[sp+1:], nil
	case '[':
		var pair []string
		if err := json.Unmarshal(trimmed, &pair); err != nil {
			return "", "", fmt.Errorf("invalid pair merge entry: %w", err)
		}
		if len(pair) != 2 || pair[0] == "" || pair[1] == "" {
			return "", "", fmt.Errorf("invalid pair merge entry (expected 2 non-empty strings, got %d)", len(pair))
		}
		return pair[0], pair[1], nil
	default:
		return "", "", fmt.Errorf("unsupported merge entry JSON %s (expected string or 2-element string array)", string(trimmed))
	}
}

func parseReplacePattern(p *stringOrRegexPatternJSON, context string) (string, error) {
	if p == nil {
		return "", fmt.Errorf("%s Replace missing pattern", context)
	}
	if p.Regex != nil {
		return "", fmt.Errorf("%s Replace regex pattern %q is not supported (expected String pattern)", context, *p.Regex)
	}
	if p.String == nil || *p.String == "" {
		return "", fmt.Errorf("%s Replace requires non-empty pattern.String", context)
	}
	return *p.String, nil
}

func parseNormalizer(raw json.RawMessage) ([]normalizerOp, bool, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil, false, nil
	}
	var node normalizerNodeJSON
	if err := json.Unmarshal(trimmed, &node); err != nil {
		return nil, false, err
	}
	switch node.Type {
	case "NFC":
		return []normalizerOp{{kind: normNFC}}, true, nil
	case "Prepend":
		return []normalizerOp{{kind: normPrepend, content: node.Prepend}}, false, nil
	case "Replace":
		pat, err := parseReplacePattern(node.Pattern, "normalizer")
		if err != nil {
			return nil, false, err
		}
		return []normalizerOp{{kind: normReplace, pattern: pat, content: node.Content}}, false, nil
	case "Sequence":
		var ops []normalizerOp
		hasNFC := false
		for i, child := range node.Normalizers {
			cOps, cNFC, err := parseNormalizer(child)
			if err != nil {
				return nil, false, fmt.Errorf("Sequence[%d]: %w", i, err)
			}
			ops = append(ops, cOps...)
			if cNFC {
				hasNFC = true
			}
		}
		return ops, hasNFC, nil
	default:
		return nil, false, fmt.Errorf("unsupported normalizer type %q (supported: null, \"NFC\", \"Prepend\", \"Replace\", \"Sequence\")", node.Type)
	}
}

func defaultGPT2PreTokConfig() preTokConfig {
	return preTokConfig{
		useRegex:                    true,
		addPrefixSpace:              false,
		caseInsensitiveContractions: false,
		prefixNonCRLFLetterNum:      false,
		digitAllowSpace:             true,
		digitMaxRun:                 0,
		punctTrailingNewlines:       false,
		newlineBranch:               false,
	}
}

type preTokScanState struct {
	hasFullSplit         bool
	splitRegex           string
	hasByteLevel         bool
	addPrefixSpace       bool
	byteUseRegex         bool
	isolateDigitsBefore  bool
	isolateDigitsAfter   bool
	isolateDigitMaxRun   int
	hasMetaspace         bool
	metaspaceReplacement string
	metaspacePrepend     string
}

func parseStandaloneDigitSplit(pat string) (maxRun int, ok bool) {
	switch strings.TrimSpace(pat) {
	case `\p{N}`, `[0-9]`, `\d`:
		return 1, true
	case `\p{N}{1,3}`, `[0-9]{1,3}`, `\d{1,3}`:
		return 3, true
	case `\p{N}+`, `[0-9]+`, `\d+`:
		return 0, true
	default:
		return 0, false
	}
}

func (st *preTokScanState) recordDigitIsolation(maxRun int) {
	if st.hasFullSplit || (st.hasByteLevel && st.byteUseRegex) {
		st.isolateDigitsAfter = true
	} else {
		st.isolateDigitsBefore = true
	}
	st.isolateDigitMaxRun = maxRun
}

func parseMetaspaceParams(replacement *string, prependScheme *string, addPrefixSpace *bool, context string) (string, string, error) {
	rep := "▁"
	if replacement != nil {
		if *replacement == "" {
			return "", "", fmt.Errorf("%s Metaspace replacement must be non-empty", context)
		}
		rep = *replacement
	}
	scheme := "always"
	if prependScheme != nil {
		switch *prependScheme {
		case "always", "first", "never":
			scheme = *prependScheme
		default:
			return "", "", fmt.Errorf("%s Metaspace unsupported prepend_scheme %q", context, *prependScheme)
		}
	} else if addPrefixSpace != nil && !*addPrefixSpace {
		scheme = "never"
	}
	return rep, scheme, nil
}

func walkPreTokenizer(raw json.RawMessage, st *preTokScanState) error {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil
	}
	var node preTokNodeJSON
	if err := json.Unmarshal(trimmed, &node); err != nil {
		return err
	}
	switch node.Type {
	case "Sequence":
		for i, child := range node.Pretokenizers {
			if err := walkPreTokenizer(child, st); err != nil {
				return fmt.Errorf("Sequence[%d]: %w", i, err)
			}
		}
	case "Digits":
		maxRun := 0
		if node.IndividualDigits != nil && *node.IndividualDigits {
			maxRun = 1
		}
		st.recordDigitIsolation(maxRun)
	case "Split":
		if node.Pattern == nil || node.Pattern.Regex == "" {
			return errors.New("Split pre_tokenizer requires non-empty pattern.Regex")
		}
		if maxRun, ok := parseStandaloneDigitSplit(node.Pattern.Regex); ok {
			st.recordDigitIsolation(maxRun)
		} else {
			st.hasFullSplit = true
			st.splitRegex = node.Pattern.Regex
		}
	case "ByteLevel":
		st.hasByteLevel = true
		if node.AddPrefixSpace != nil {
			st.addPrefixSpace = *node.AddPrefixSpace
		}
		if node.UseRegex != nil {
			st.byteUseRegex = *node.UseRegex
		} else {
			st.byteUseRegex = true
		}
	case "Metaspace":
		rep, scheme, err := parseMetaspaceParams(node.Replacement, node.PrependScheme, node.AddPrefixSpace, "pre_tokenizer")
		if err != nil {
			return err
		}
		st.hasMetaspace = true
		st.metaspaceReplacement = rep
		st.metaspacePrepend = scheme
	default:
		return fmt.Errorf("unsupported pre_tokenizer type %q (supported: null, \"ByteLevel\", \"Split\", \"Digits\", \"Metaspace\", \"Sequence\")", node.Type)
	}
	return nil
}

func parsePreTokenizer(raw json.RawMessage) (preTokConfig, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return defaultGPT2PreTokConfig(), nil
	}
	var st preTokScanState
	if err := walkPreTokenizer(trimmed, &st); err != nil {
		return preTokConfig{}, err
	}

	cfg := defaultGPT2PreTokConfig()
	cfg.explicit = true
	cfg.byteLevel = st.hasByteLevel
	cfg.isolateDigitsBefore = st.isolateDigitsBefore
	cfg.isolateDigitsAfter = st.isolateDigitsAfter
	cfg.isolateDigitMaxRun = st.isolateDigitMaxRun
	cfg.metaspace = st.hasMetaspace
	cfg.metaspaceReplacement = st.metaspaceReplacement
	cfg.metaspacePrepend = st.metaspacePrepend
	if st.hasByteLevel {
		cfg.addPrefixSpace = st.addPrefixSpace
	}
	if st.hasFullSplit {
		cfg.useRegex = true
		pat := st.splitRegex
		cfg.caseInsensitiveContractions = strings.Contains(pat, "(?i:")
		cfg.prefixNonCRLFLetterNum = strings.Contains(pat, `[^\r\n\p{L}\p{N}]?\p{L}+`)
		cfg.punctTrailingNewlines = strings.Contains(pat, `[\r\n]*`)
		cfg.newlineBranch = strings.Contains(pat, `\s*[\r\n]+`)

		switch {
		case strings.Contains(pat, `\p{N}{1,3}`):
			cfg.digitMaxRun = 3
			cfg.digitAllowSpace = false
		case strings.Contains(pat, ` ?\p{N}+`):
			cfg.digitMaxRun = 0
			cfg.digitAllowSpace = true
		case strings.Contains(pat, `\p{N}+`):
			cfg.digitMaxRun = 0
			cfg.digitAllowSpace = false
		case strings.Contains(pat, `\p{N}`):
			cfg.digitMaxRun = 1
			cfg.digitAllowSpace = false
		default:
			cfg.digitMaxRun = 0
			cfg.digitAllowSpace = true
		}
		return cfg, nil
	}
	if st.hasByteLevel {
		cfg.useRegex = st.byteUseRegex
	} else if st.hasMetaspace || st.isolateDigitsBefore || st.isolateDigitsAfter {
		cfg.useRegex = false
	}
	return cfg, nil
}

func walkDecoder(raw json.RawMessage, cfg *decoderConfig) error {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil
	}
	var node decoderNodeJSON
	if err := json.Unmarshal(trimmed, &node); err != nil {
		return err
	}
	switch node.Type {
	case "Sequence":
		for i, child := range node.Decoders {
			if err := walkDecoder(child, cfg); err != nil {
				return fmt.Errorf("Sequence[%d]: %w", i, err)
			}
		}
	case "ByteLevel":
		cfg.byteLevel = true
	case "ByteFallback":
		cfg.byteFallback = true
	case "Fuse":
		cfg.fuse = true
	case "Replace":
		pat, err := parseReplacePattern(node.Pattern, "decoder")
		if err != nil {
			return err
		}
		cfg.replaces = append(cfg.replaces, replaceRule{old: pat, new: node.Content})
	case "Strip":
		if node.Start < 0 || node.Stop < 0 {
			return fmt.Errorf("decoder Strip start=%d stop=%d must be non-negative", node.Start, node.Stop)
		}
		if node.Content != "" && (node.Start > 0 || node.Stop > 0) {
			rule := stripRule{content: node.Content, start: node.Start, stop: node.Stop}
			if cfg.fuse {
				cfg.stripStream = append(cfg.stripStream, rule)
			} else {
				cfg.stripPerTok = append(cfg.stripPerTok, rule)
			}
		}
	case "Metaspace":
		rep, scheme, err := parseMetaspaceParams(node.Replacement, node.PrependScheme, node.AddPrefixSpace, "decoder")
		if err != nil {
			return err
		}
		cfg.replaces = append(cfg.replaces, replaceRule{old: rep, new: " "})
		if scheme != "never" {
			cfg.stripStream = append(cfg.stripStream, stripRule{content: " ", start: 1, stop: 0})
		}
	default:
		return fmt.Errorf("unsupported decoder type %q (supported: null, \"ByteLevel\", \"Replace\", \"ByteFallback\", \"Fuse\", \"Strip\", \"Metaspace\", \"Sequence\")", node.Type)
	}
	return nil
}

func parseDecoder(raw json.RawMessage) (decoderConfig, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return decoderConfig{}, nil
	}
	cfg := decoderConfig{explicit: true}
	if err := walkDecoder(trimmed, &cfg); err != nil {
		return decoderConfig{}, err
	}
	return cfg, nil
}

// VocabSize returns the tokenizer vocabulary size (max token ID + 1).
func (t *Tokenizer) VocabSize() int {
	if t == nil {
		return 0
	}
	return t.vocabSize
}

// TokenToID looks up a token string (checking added tokens first, then base vocab).
func (t *Tokenizer) TokenToID(tok string) (int32, bool) {
	if t == nil {
		return 0, false
	}
	if at, ok := t.addedByContent[tok]; ok {
		return at.ID, true
	}
	id, ok := t.vocab[tok]
	return id, ok
}

// IDToToken looks up the string representation for a token ID.
func (t *Tokenizer) IDToToken(id int32) (string, bool) {
	if t == nil {
		return "", false
	}
	tok, ok := t.idToToken[id]
	return tok, ok
}

// IsSpecial reports whether id is marked special in added_tokens.
func (t *Tokenizer) IsSpecial(id int32) bool {
	if t == nil {
		return false
	}
	at, ok := t.addedByID[id]
	return ok && at.Special
}

// Encode converts text into a slice of token IDs, preserving added/special tokens via
// exact longest-match before running Byte-Level pre-tokenization and BPE merges.
func (t *Tokenizer) Encode(text string) []int32 {
	if t == nil || text == "" {
		return nil
	}
	if !t.hasAddedTokens {
		return t.encodeSegment(text, nil)
	}

	var out []int32
	segStart := 0
	pos := 0
	for pos < len(text) {
		cands := t.addedByFirstByte[text[pos]]
		matched := false
		for _, cand := range cands {
			clen := len(cand.Content)
			if pos+clen > len(text) || text[pos:pos+clen] != cand.Content {
				continue
			}
			if cand.SingleWord && !isWordBoundary(text, pos, pos+clen) {
				continue
			}
			seg := text[segStart:pos]
			if cand.LStrip {
				seg = strings.TrimRightFunc(seg, unicode.IsSpace)
			}
			if seg != "" {
				out = t.encodeSegment(seg, out)
			}
			out = append(out, cand.ID)
			pos += clen
			if cand.RStrip {
				for pos < len(text) {
					r, sz := utf8.DecodeRuneInString(text[pos:])
					if !unicode.IsSpace(r) {
						break
					}
					pos += sz
				}
			}
			segStart = pos
			matched = true
			break
		}
		if !matched {
			pos++
		}
	}
	if segStart < len(text) {
		out = t.encodeSegment(text[segStart:], out)
	}
	return out
}

func isWordBoundary(s string, start, end int) bool {
	if start > 0 {
		r, _ := utf8.DecodeLastRuneInString(s[:start])
		if isWordRune(r) {
			return false
		}
	}
	if end < len(s) {
		r, _ := utf8.DecodeRuneInString(s[end:])
		if isWordRune(r) {
			return false
		}
	}
	return true
}

func isWordRune(r rune) bool {
	return unicode.IsLetter(r) || unicode.IsNumber(r) || r == '_'
}

func splitIsolatedDigits(s string, maxRun int, fn func(span string, isDigit bool)) {
	pos := 0
	for pos < len(s) {
		r, sz := utf8.DecodeRuneInString(s[pos:])
		if unicode.IsNumber(r) {
			if maxRun == 1 {
				fn(s[pos:pos+sz], true)
				pos += sz
				continue
			}
			next := consumeNumbers(s, pos+sz, max(maxRun-1, 0))
			fn(s[pos:next], true)
			pos = next
			continue
		}
		start := pos
		pos += sz
		for pos < len(s) {
			r2, sz2 := utf8.DecodeRuneInString(s[pos:])
			if unicode.IsNumber(r2) {
				break
			}
			pos += sz2
		}
		fn(s[start:pos], false)
	}
}

func (t *Tokenizer) applyNormalizers(seg string) string {
	for _, op := range t.normalizers {
		switch op.kind {
		case normNFC:
			seg = normalizeNFCPreservingInvalidUTF8(seg)
		case normPrepend:
			if seg != "" {
				seg = op.content + seg
			}
		case normReplace:
			seg = strings.ReplaceAll(seg, op.pattern, op.content)
		}
	}
	return seg
}

func emitMetaspace(seg, rep, prependScheme string, emit func(piece string)) {
	if seg == "" {
		return
	}
	seg = strings.ReplaceAll(seg, " ", rep)
	if (prependScheme == "always" || prependScheme == "first") && !strings.HasPrefix(seg, rep) {
		seg = rep + seg
	}
	start := 0
	for start < len(seg) {
		searchFrom := start + 1
		if strings.HasPrefix(seg[start:], rep) {
			searchFrom = start + len(rep)
		}
		if searchFrom >= len(seg) {
			emit(seg[start:])
			return
		}
		idx := strings.Index(seg[searchFrom:], rep)
		if idx < 0 {
			emit(seg[start:])
			return
		}
		next := searchFrom + idx
		emit(seg[start:next])
		start = next
	}
}

func (t *Tokenizer) forEachPreToken(seg string, emit func(piece string)) {
	if seg == "" {
		return
	}
	seg = t.applyNormalizers(seg)
	if seg == "" {
		return
	}
	if t.preTok.metaspace {
		emitMetaspace(seg, t.preTok.metaspaceReplacement, t.preTok.metaspacePrepend, emit)
		return
	}
	if t.preTok.addPrefixSpace && seg[0] != ' ' {
		seg = " " + seg
	}
	emitRegexSpan := func(span string) {
		if span == "" {
			return
		}
		if !t.preTok.useRegex {
			if t.preTok.isolateDigitsAfter {
				splitIsolatedDigits(span, t.preTok.isolateDigitMaxRun, func(sub string, _ bool) {
					emit(sub)
				})
				return
			}
			emit(span)
			return
		}
		for pos := 0; pos < len(span); {
			next := nextPreToken(span, pos, t.preTok)
			piece := span[pos:next]
			if t.preTok.isolateDigitsAfter {
				splitIsolatedDigits(piece, t.preTok.isolateDigitMaxRun, func(sub string, _ bool) {
					emit(sub)
				})
			} else {
				emit(piece)
			}
			pos = next
		}
	}
	if t.preTok.isolateDigitsBefore {
		splitIsolatedDigits(seg, t.preTok.isolateDigitMaxRun, func(span string, isDigit bool) {
			if isDigit {
				emit(span)
			} else {
				emitRegexSpan(span)
			}
		})
		return
	}
	emitRegexSpan(seg)
}

func (t *Tokenizer) preTokenizeSegment(seg string) []string {
	var pieces []string
	t.forEachPreToken(seg, func(piece string) {
		pieces = append(pieces, piece)
	})
	return pieces
}

func (t *Tokenizer) encodeSegment(seg string, dst []int32) []int32 {
	t.forEachPreToken(seg, func(piece string) {
		dst = t.encodePiece(piece, dst)
	})
	return dst
}

func (t *Tokenizer) encodePiece(piece string, dst []int32) []int32 {
	if piece == "" {
		return dst
	}
	var word []string
	if t.byteLevel {
		n := len(piece)
		// Fast path: 1-byte piece needs no merges.
		if n == 1 {
			sym := byteToUnicodeStr[piece[0]]
			if id, ok := t.vocab[sym]; ok {
				return append(dst, id)
			}
			if t.hasUnk {
				return append(dst, t.unkID)
			}
			return dst
		}
		word = make([]string, n)
		for i := 0; i < n; i++ {
			word[i] = byteToUnicodeStr[piece[i]]
		}
	} else {
		word = make([]string, 0, len(piece))
		for i := 0; i < len(piece); {
			r, sz := utf8.DecodeRuneInString(piece[i:])
			if r == utf8.RuneError && sz == 1 && !strings.HasPrefix(piece[i:], "\uFFFD") {
				if t.byteFallback {
					bf := byteFallbackStr[piece[i]]
					if _, ok := t.vocab[bf]; ok {
						word = append(word, bf)
						i++
						continue
					}
				}
				word = append(word, "")
				i++
				continue
			}
			ch := piece[i : i+sz]
			if _, ok := t.vocab[ch]; ok {
				word = append(word, ch)
			} else if t.byteFallback {
				for j := 0; j < sz; j++ {
					bf := byteFallbackStr[piece[i+j]]
					if _, ok := t.vocab[bf]; ok {
						word = append(word, bf)
					} else {
						word = append(word, "")
					}
				}
			} else {
				word = append(word, "")
			}
			i += sz
		}
	}

	nextWord := make([]string, 0, len(word))
	for len(word) > 1 {
		bestRank := -1
		var bestPair mergePair
		for i := 0; i+1 < len(word); i++ {
			p := mergePair{a: word[i], b: word[i+1]}
			if rank, ok := t.merges[p]; ok {
				if bestRank < 0 || rank < bestRank {
					bestRank = rank
					bestPair = p
				}
			}
		}
		if bestRank < 0 {
			break
		}
		merged := bestPair.a + bestPair.b
		nextWord = nextWord[:0]
		for i := 0; i < len(word); {
			if i+1 < len(word) && word[i] == bestPair.a && word[i+1] == bestPair.b {
				nextWord = append(nextWord, merged)
				i += 2
			} else {
				nextWord = append(nextWord, word[i])
				i++
			}
		}
		word, nextWord = nextWord, word
	}

	lastWasUnk := false
	for _, sym := range word {
		if sym != "" {
			if id, ok := t.vocab[sym]; ok {
				dst = append(dst, id)
				lastWasUnk = false
				continue
			}
		}
		if t.hasUnk && (!t.fuseUnk || !lastWasUnk) {
			dst = append(dst, t.unkID)
			lastWasUnk = true
		}
	}
	return dst
}

func matchContraction(s string, i int, caseInsensitive bool) int {
	if s[i] != '\'' || i+1 >= len(s) {
		return 0
	}
	c1 := s[i+1]
	if caseInsensitive && c1 >= 'A' && c1 <= 'Z' {
		c1 += 'a' - 'A'
	}
	switch c1 {
	case 's', 't', 'm', 'd':
		return 2
	case 'r', 'v', 'l':
		if i+2 >= len(s) {
			return 0
		}
		c2 := s[i+2]
		if caseInsensitive && c2 >= 'A' && c2 <= 'Z' {
			c2 += 'a' - 'A'
		}
		if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l') {
			return 3
		}
	}
	return 0
}

func isPunctOrSym(r rune) bool {
	return !unicode.IsSpace(r) && !unicode.IsLetter(r) && !unicode.IsNumber(r)
}

func consumeLetters(s string, i int) int {
	for i < len(s) {
		r, sz := utf8.DecodeRuneInString(s[i:])
		if !unicode.IsLetter(r) {
			break
		}
		i += sz
	}
	return i
}

func consumeNumbers(s string, i int, maxRun int) int {
	count := 0
	for i < len(s) {
		if maxRun > 0 && count >= maxRun {
			break
		}
		r, sz := utf8.DecodeRuneInString(s[i:])
		if !unicode.IsNumber(r) {
			break
		}
		i += sz
		count++
	}
	return i
}

func consumePunctAndNewlines(s string, i int, trailingNewlines bool) int {
	for i < len(s) {
		r, sz := utf8.DecodeRuneInString(s[i:])
		if !isPunctOrSym(r) {
			break
		}
		i += sz
	}
	if trailingNewlines {
		for i < len(s) && (s[i] == '\r' || s[i] == '\n') {
			i++
		}
	}
	return i
}

// nextPreToken scans one pre-token starting at byte offset i in s, implementing
// GPT-2 / Llama-3 / SmolLM2 / Qwen2.5 regex splitting without RE2 lookahead limits.
func nextPreToken(s string, i int, cfg preTokConfig) int {
	// Branch 1: English contractions ('s, 't, 're, 've, 'm, 'll, 'd).
	if n := matchContraction(s, i, cfg.caseInsensitiveContractions); n > 0 {
		return i + n
	}

	r0, sz0 := utf8.DecodeRuneInString(s[i:])

	// Branch 2: Optional prefix + Unicode letters (\p{L}+).
	if unicode.IsLetter(r0) {
		return consumeLetters(s, i+sz0)
	}
	if i+sz0 < len(s) {
		allowPrefix := false
		if cfg.prefixNonCRLFLetterNum {
			allowPrefix = r0 != '\r' && r0 != '\n' && !unicode.IsNumber(r0)
		} else {
			allowPrefix = r0 == ' '
		}
		if allowPrefix {
			r1, sz1 := utf8.DecodeRuneInString(s[i+sz0:])
			if unicode.IsLetter(r1) {
				return consumeLetters(s, i+sz0+sz1)
			}
		}
	}

	// Branch 3: Digits (\p{N}{1,3}, \p{N}, or  ?\p{N}+).
	if unicode.IsNumber(r0) {
		if cfg.digitMaxRun == 1 {
			return i + sz0
		}
		return consumeNumbers(s, i+sz0, max(cfg.digitMaxRun-1, 0))
	}
	if cfg.digitAllowSpace && r0 == ' ' && i+sz0 < len(s) {
		r1, sz1 := utf8.DecodeRuneInString(s[i+sz0:])
		if unicode.IsNumber(r1) {
			return consumeNumbers(s, i+sz0+sz1, 0)
		}
	}

	// Branch 4: Optional single space + non-space non-letter non-number (+ optional [\r\n]*).
	if isPunctOrSym(r0) {
		return consumePunctAndNewlines(s, i+sz0, cfg.punctTrailingNewlines)
	}
	if r0 == ' ' && i+sz0 < len(s) {
		r1, sz1 := utf8.DecodeRuneInString(s[i+sz0:])
		if isPunctOrSym(r1) {
			return consumePunctAndNewlines(s, i+sz0+sz1, cfg.punctTrailingNewlines)
		}
	}

	// Whitespace branches (5: \s*[\r\n]+, 6: \s+(?!\S), 7: \s+).
	if unicode.IsSpace(r0) {
		end := i
		prevStart := i
		lastNewlineEnd := -1
		for end < len(s) {
			r, sz := utf8.DecodeRuneInString(s[end:])
			if !unicode.IsSpace(r) {
				break
			}
			prevStart = end
			end += sz
			if r == '\r' || r == '\n' {
				lastNewlineEnd = end
			}
		}
		// Branch 5: \s*[\r\n]+
		if cfg.newlineBranch && lastNewlineEnd > i {
			return lastNewlineEnd
		}
		// Branch 6: \s+(?!\S)
		if end == len(s) {
			return end
		}
		if prevStart > i {
			return prevStart
		}
		// Branch 7: \s+
		return end
	}

	// Fallback guarantees forward progress for any unexpected byte.
	return i + sz0
}

func hexNibble(c byte) (byte, bool) {
	switch {
	case c >= '0' && c <= '9':
		return c - '0', true
	case c >= 'A' && c <= 'F':
		return c - 'A' + 10, true
	case c >= 'a' && c <= 'f':
		return c - 'a' + 10, true
	default:
		return 0, false
	}
}

func parseByteFallbackToken(tok string) (byte, bool) {
	if len(tok) != 6 || tok[0] != '<' || tok[1] != '0' || tok[2] != 'x' || tok[5] != '>' {
		return 0, false
	}
	hi, ok1 := hexNibble(tok[3])
	lo, ok2 := hexNibble(tok[4])
	if !ok1 || !ok2 {
		return 0, false
	}
	return (hi << 4) | lo, true
}

func applyStripString(s string, rule stripRule) string {
	if rule.content == "" {
		return s
	}
	for i := 0; i < rule.start && strings.HasPrefix(s, rule.content); i++ {
		s = s[len(rule.content):]
	}
	for i := 0; i < rule.stop && strings.HasSuffix(s, rule.content); i++ {
		s = s[:len(s)-len(rule.content)]
	}
	return s
}

func (t *Tokenizer) appendDecodedTokenBytes(dst []byte, id int32, skipSpecial bool) []byte {
	if at, ok := t.addedByID[id]; ok {
		if skipSpecial && at.Special {
			return dst
		}
		return append(dst, at.Content...)
	}
	tok, ok := t.idToToken[id]
	if !ok {
		return dst
	}
	if t.dec.byteLevel {
		for _, r := range tok {
			if b, ok := unicodeToByte[r]; ok {
				dst = append(dst, b)
			} else {
				dst = utf8.AppendRune(dst, r)
			}
		}
		return dst
	}
	for _, rep := range t.dec.replaces {
		tok = strings.ReplaceAll(tok, rep.old, rep.new)
	}
	if t.dec.byteFallback {
		if b, ok := parseByteFallbackToken(tok); ok {
			return append(dst, b)
		}
	}
	for _, sr := range t.dec.stripPerTok {
		tok = applyStripString(tok, sr)
	}
	return append(dst, tok...)
}

// Decode converts a sequence of token IDs back into a UTF-8 string.
// When skipSpecial is true, tokens marked special in added_tokens are omitted.
func (t *Tokenizer) Decode(ids []int32, skipSpecial bool) string {
	if t == nil || len(ids) == 0 {
		return ""
	}
	if t.dec.byteLevel && len(t.dec.stripStream) == 0 && !t.dec.byteFallback && len(t.dec.replaces) == 0 && len(t.dec.stripPerTok) == 0 {
		raw := make([]byte, 0, len(ids)*4)
		for _, id := range ids {
			raw = t.appendDecodedTokenBytes(raw, id, skipSpecial)
		}
		return string(raw)
	}
	sd := t.NewStreamDecoder(skipSpecial)
	var sb strings.Builder
	sb.Grow(len(ids) * 4)
	for _, id := range ids {
		if chunk := sd.Push(id); chunk != "" {
			sb.WriteString(chunk)
		}
	}
	if tail := sd.Flush(); tail != "" {
		sb.WriteString(tail)
	}
	return sb.String()
}

// StreamDecoder incrementally decodes token IDs into valid UTF-8 chunks, holding
// trailing incomplete 1–3 byte UTF-8 prefixes until subsequent tokens complete them.
type StreamDecoder struct {
	tok           *Tokenizer
	skipSpecial   bool
	pending       []byte
	stripStartRem []int
	holdBackBytes int
}

// NewStreamDecoder constructs a stateful streaming UTF-8 decoder.
func (t *Tokenizer) NewStreamDecoder(skipSpecial bool) *StreamDecoder {
	sd := &StreamDecoder{
		tok:         t,
		skipSpecial: skipSpecial,
	}
	if t != nil && len(t.dec.stripStream) > 0 {
		sd.stripStartRem = make([]int, len(t.dec.stripStream))
		for i, sr := range t.dec.stripStream {
			sd.stripStartRem[i] = sr.start
			sd.holdBackBytes += sr.stop * len(sr.content)
		}
	}
	return sd
}

func lossyUTF8(b []byte) string {
	if utf8.Valid(b) {
		return string(b)
	}
	var sb strings.Builder
	sb.Grow(len(b))
	for i := 0; i < len(b); {
		r, sz := utf8.DecodeRune(b[i:])
		sb.WriteRune(r)
		i += sz
	}
	return sb.String()
}

// consumeLeadingStrips applies pending stream-start strip rules to sd.pending.
// Returns true if more bytes are needed before emitting anything.
func (sd *StreamDecoder) consumeLeadingStrips() bool {
	if sd.tok == nil || len(sd.stripStartRem) == 0 {
		return false
	}
	for i, sr := range sd.tok.dec.stripStream {
		cBytes := []byte(sr.content)
		if len(cBytes) == 0 {
			sd.stripStartRem[i] = 0
			continue
		}
		for sd.stripStartRem[i] > 0 {
			if len(sd.pending) == 0 {
				return true
			}
			if bytes.HasPrefix(sd.pending, cBytes) {
				rem := len(sd.pending) - len(cBytes)
				copy(sd.pending[:rem], sd.pending[len(cBytes):])
				sd.pending = sd.pending[:rem]
				sd.stripStartRem[i]--
				continue
			}
			if len(sd.pending) < len(cBytes) && bytes.HasPrefix(cBytes, sd.pending) {
				return true
			}
			sd.stripStartRem[i] = 0
		}
	}
	return false
}

// Push appends one token ID and returns any newly completed valid UTF-8 prefix.
func (sd *StreamDecoder) Push(id int32) string {
	if sd == nil || sd.tok == nil {
		return ""
	}
	sd.pending = sd.tok.appendDecodedTokenBytes(sd.pending, id, sd.skipSpecial)
	if len(sd.pending) == 0 {
		return ""
	}
	if sd.consumeLeadingStrips() || len(sd.pending) == 0 {
		return ""
	}

	limit := len(sd.pending)
	if sd.holdBackBytes > 0 {
		if limit <= sd.holdBackBytes {
			return ""
		}
		limit -= sd.holdBackBytes
	}

	emitEnd := 0
	for emitEnd < limit {
		r, sz := utf8.DecodeRune(sd.pending[emitEnd:])
		if r == utf8.RuneError && sz == 1 && !utf8.FullRune(sd.pending[emitEnd:]) {
			break
		}
		if emitEnd+sz > limit {
			break
		}
		emitEnd += sz
	}
	if emitEnd == 0 {
		return ""
	}
	out := lossyUTF8(sd.pending[:emitEnd])
	rem := len(sd.pending) - emitEnd
	if rem > 0 {
		copy(sd.pending[:rem], sd.pending[emitEnd:])
	}
	sd.pending = sd.pending[:rem]
	return out
}

// Flush emits any remaining buffered bytes at end-of-stream and resets the buffer.
func (sd *StreamDecoder) Flush() string {
	if sd == nil {
		return ""
	}
	for i := range sd.stripStartRem {
		sd.stripStartRem[i] = 0
	}
	if len(sd.pending) == 0 {
		return ""
	}
	if sd.tok != nil {
		for _, sr := range sd.tok.dec.stripStream {
			if sr.stop <= 0 || sr.content == "" {
				continue
			}
			cBytes := []byte(sr.content)
			for i := 0; i < sr.stop && bytes.HasSuffix(sd.pending, cBytes); i++ {
				sd.pending = sd.pending[:len(sd.pending)-len(cBytes)]
			}
		}
	}
	if len(sd.pending) == 0 {
		return ""
	}
	out := lossyUTF8(sd.pending)
	sd.pending = sd.pending[:0]
	return out
}

// Reset clears any buffered incomplete bytes and restores initial stream strip state.
func (sd *StreamDecoder) Reset() {
	if sd == nil {
		return
	}
	sd.pending = sd.pending[:0]
	if sd.tok != nil && len(sd.stripStartRem) == len(sd.tok.dec.stripStream) {
		for i, sr := range sd.tok.dec.stripStream {
			sd.stripStartRem[i] = sr.start
		}
	}
}
