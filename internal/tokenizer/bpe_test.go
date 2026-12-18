package tokenizer

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

// buildByteVocab creates a complete 256-byte ByteLevel BPE base vocab plus extra merged tokens.
func buildByteVocab(extra ...string) map[string]int32 {
	vocab := make(map[string]int32, 256+len(extra))
	var nextID int32
	for b := 0; b < 256; b++ {
		vocab[byteToUnicodeStr[b]] = nextID
		nextID++
	}
	for _, tok := range extra {
		if _, exists := vocab[tok]; !exists {
			vocab[tok] = nextID
			nextID++
		}
	}
	return vocab
}

func makeTestTokenizerJSON(t *testing.T, pairMerges bool, preTokPattern string) []byte {
	t.Helper()

	sp := byteToUnicodeStr[' ']
	nl := byteToUnicodeStr['\n']

	vocab := buildByteVocab(
		"He", "ll", "lo", "Hel", "Hell", "Hello",
		sp+"w", sp+"wo", sp+"wor", sp+"worl", sp+"world",
		"do", "don", "'t", "'v", "'ve",
		"us", "use", "user",
		"12", "123", "45", "456",
		sp+sp, nl+nl,
	)

	mergePairs := [][2]string{
		{"H", "e"},
		{"l", "l"},
		{"He", "ll"},
		{"Hell", "o"},
		{sp, "w"},
		{sp + "w", "o"},
		{sp + "wo", "r"},
		{sp + "wor", "l"},
		{sp + "worl", "d"},
		{"d", "o"},
		{"do", "n"},
		{"'", "t"},
		{"'", "v"},
		{"'v", "e"},
		{"u", "s"},
		{"us", "e"},
		{"use", "r"},
		{"1", "2"},
		{"12", "3"},
		{"4", "5"},
		{"45", "6"},
		{sp, sp},
		{nl, nl},
	}

	var merges any
	if pairMerges {
		merges = mergePairs
	} else {
		strMerges := make([]string, len(mergePairs))
		for i, p := range mergePairs {
			strMerges[i] = p[0] + " " + p[1]
		}
		merges = strMerges
	}

	var preTok any
	if preTokPattern != "" {
		preTok = map[string]any{
			"type": "Sequence",
			"pretokenizers": []any{
				map[string]any{
					"type":     "Split",
					"pattern":  map[string]any{"Regex": preTokPattern},
					"behavior": "Isolated",
					"invert":   false,
				},
				map[string]any{
					"type":             "ByteLevel",
					"add_prefix_space": false,
					"trim_offsets":     true,
					"use_regex":        false,
				},
			},
		}
	} else {
		preTok = map[string]any{
			"type":             "ByteLevel",
			"add_prefix_space": false,
			"trim_offsets":     true,
			"use_regex":        true,
		}
	}

	base := int32(len(vocab))
	doc := map[string]any{
		"version": "1.0",
		"added_tokens": []any{
			map[string]any{"id": base, "content": "<|endoftext|>", "special": true},
			map[string]any{"id": base + 1, "content": "<|im_start|>", "special": true},
			map[string]any{"id": base + 2, "content": "<|im_end|>", "special": true},
			map[string]any{"id": base + 3, "content": "<|im|", "special": true},
			map[string]any{"id": base + 4, "content": "<tool>", "special": false},
		},
		"pre_tokenizer": preTok,
		"model": map[string]any{
			"type":   "BPE",
			"vocab":  vocab,
			"merges": merges,
		},
	}

	raw, err := json.Marshal(doc)
	if err != nil {
		t.Fatalf("marshal test tokenizer: %v", err)
	}
	return raw
}

const (
	llama3Pattern = `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
	qwen25Pattern = `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
)

func TestMergeFormatsEquivalent(t *testing.T) {
	tokLegacy, err := Parse(makeTestTokenizerJSON(t, false, llama3Pattern))
	if err != nil {
		t.Fatalf("Parse legacy merges: %v", err)
	}
	tokPairs, err := Parse(makeTestTokenizerJSON(t, true, llama3Pattern))
	if err != nil {
		t.Fatalf("Parse pair merges: %v", err)
	}

	samples := []string{
		"Hello world",
		"don't I've 1234567",
		"<|im_start|>user\nHello world<|im_end|>",
		"   \n\n\t  Hello",
	}
	for _, s := range samples {
		idsA := tokLegacy.Encode(s)
		idsB := tokPairs.Encode(s)
		if !reflect.DeepEqual(idsA, idsB) {
			t.Fatalf("merge format mismatch for %q:\nlegacy=%v\npairs =%v", s, idsA, idsB)
		}
		if got := tokPairs.Decode(idsB, false); got != s {
			t.Fatalf("round-trip failed for %q: got %q", s, got)
		}
	}

	// Verify merges actually applied: "Hello" must be a single token, not 5 byte tokens.
	helloID, ok := tokPairs.TokenToID("Hello")
	if !ok {
		t.Fatalf("expected Hello in vocab")
	}
	if ids := tokPairs.Encode("Hello"); !reflect.DeepEqual(ids, []int32{helloID}) {
		t.Fatalf("expected single merged token [%d] for \"Hello\", got %v", helloID, ids)
	}
}

func TestSpecialTokenLongestMatchAndSkipSpecial(t *testing.T) {
	tok, err := Parse(makeTestTokenizerJSON(t, true, llama3Pattern))
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}

	imStart, _ := tok.TokenToID("<|im_start|>")
	imEnd, _ := tok.TokenToID("<|im_end|>")
	imShort, _ := tok.TokenToID("<|im|")
	toolTok, _ := tok.TokenToID("<tool>")
	userID, _ := tok.TokenToID("user")
	helloID, _ := tok.TokenToID("Hello")
	nlID, _ := tok.TokenToID(byteToUnicodeStr['\n'])

	if !tok.IsSpecial(imStart) || !tok.IsSpecial(imEnd) || tok.IsSpecial(toolTok) || tok.IsSpecial(helloID) {
		t.Fatalf("unexpected IsSpecial flags")
	}

	input := "<|im_start|>user\nHello<|im_end|>"
	ids := tok.Encode(input)
	want := []int32{imStart, userID, nlID, helloID, imEnd}
	if !reflect.DeepEqual(ids, want) {
		t.Fatalf("Encode(%q) = %v, want %v", input, ids, want)
	}
	if got := tok.Decode(ids, false); got != input {
		t.Fatalf("Decode(skipSpecial=false) = %q, want %q", got, input)
	}
	if got := tok.Decode(ids, true); got != "user\nHello" {
		t.Fatalf("Decode(skipSpecial=true) = %q, want %q", got, "user\nHello")
	}

	// Longest-match must prefer <|im_start|> over <|im| when both could match at position 0,
	// and still match <|im| when it appears on its own, plus preserve non-special added tokens.
	mix := "<|im_start|><|im|><tool>Hello<|im_end|>"
	mixIDs := tok.Encode(mix)
	if mixIDs[0] != imStart || mixIDs[1] != imShort {
		t.Fatalf("longest-match failed: got prefix %v, want [%d %d]", mixIDs[:2], imStart, imShort)
	}
	if got := tok.Decode(mixIDs, true); got != "><tool>Hello" {
		t.Fatalf("Decode(mix, skipSpecial=true) = %q, want %q", got, "><tool>Hello")
	}
	if got := tok.Decode(mixIDs, false); got != mix {
		t.Fatalf("Decode(mix, skipSpecial=false) = %q, want %q", got, mix)
	}
}

func TestPreTokenizerDigitsAndWhitespace(t *testing.T) {
	llamaTok, err := Parse(makeTestTokenizerJSON(t, true, llama3Pattern))
	if err != nil {
		t.Fatalf("Parse llama3: %v", err)
	}
	qwenTok, err := Parse(makeTestTokenizerJSON(t, true, qwen25Pattern))
	if err != nil {
		t.Fatalf("Parse qwen2.5: %v", err)
	}
	gpt2Tok, err := Parse(makeTestTokenizerJSON(t, false, ""))
	if err != nil {
		t.Fatalf("Parse gpt2: %v", err)
	}

	// Llama-3 splits "1234567" into ["123", "456", "7"] -> 3 tokens with our merges.
	id123, _ := llamaTok.TokenToID("123")
	id456, _ := llamaTok.TokenToID("456")
	id7, _ := llamaTok.TokenToID("7")
	if got := llamaTok.Encode("1234567"); !reflect.DeepEqual(got, []int32{id123, id456, id7}) {
		t.Fatalf("llama3 digits Encode(\"1234567\") = %v, want [%d %d %d]", got, id123, id456, id7)
	}

	// Qwen2.5 splits "1234567" into single digits -> 7 tokens (even though "123" is in merges!).
	if got := qwenTok.Encode("1234567"); len(got) != 7 {
		t.Fatalf("qwen2.5 digits Encode(\"1234567\") produced %d tokens (%v), want 7 single digits", len(got), got)
	}

	// Check exact pre-token splits directly for Llama-3 vs GPT-2.
	splitAll := func(s string, cfg preTokConfig) []string {
		var pieces []string
		for pos := 0; pos < len(s); {
			next := nextPreToken(s, pos, cfg)
			pieces = append(pieces, s[pos:next])
			pos = next
		}
		return pieces
	}

	// Contractions (case-insensitive in Llama-3) and trailing whitespace \s+(?!\S).
	gotPieces := splitAll("don't I'VE   hello  \n\n  world", llamaTok.preTok)
	wantPieces := []string{"don", "'t", " I", "'VE", "  ", " hello", "  \n\n", " ", " world"}
	if !reflect.DeepEqual(gotPieces, wantPieces) {
		t.Fatalf("llama3 pre-tokens = %q, want %q", gotPieces, wantPieces)
	}

	gotWS := splitAll("   \n\t  ", llamaTok.preTok)
	wantWS := []string{"   \n", "\t  "}
	if !reflect.DeepEqual(gotWS, wantWS) {
		t.Fatalf("llama3 whitespace pre-tokens = %q, want %q", gotWS, wantWS)
	}

	gotGPT2Num := splitAll(" 1234567", gpt2Tok.preTok)
	wantGPT2Num := []string{" 1234567"}
	if !reflect.DeepEqual(gotGPT2Num, wantGPT2Num) {
		t.Fatalf("gpt2 number pre-tokens = %q, want %q", gotGPT2Num, wantGPT2Num)
	}
}

func TestRoundTripCategories(t *testing.T) {
	configs := []struct {
		name    string
		pattern string
	}{
		{"llama3", llama3Pattern},
		{"qwen25", qwen25Pattern},
		{"gpt2", ""},
	}
	cases := []struct {
		name string
		text string
	}{
		{"empty", ""},
		{"ascii", "The quick brown fox jumps over the lazy dog."},
		{"contractions", "don't I've we're you'll he'd I'm it's WON'T SHE'VE"},
		{"whitespace", "   \n\t  \r\n  leading   and   trailing   "},
		{"numbers", "0 1 12 123 1234567 3.14159 -42"},
		{"punctuation", "Hello, world! (a+b)*c == [1, 2, 3]; foo::bar -> baz?"},
		{"code", "func main() {\n\tfmt.Println(\"hi\\n\")\n}\n"},
		{"polish_utf8", "zażółć gęślą jaźń ZAŻÓŁĆ GĘŚLĄ JAŹŃ"},
		{"emoji_and_cjk", "Hello 🚀✨🔥 日本語 中文 한국어"},
		{"chatml", "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nzażółć 🚀<|im_end|>\n<|im_start|>assistant\n"},
	}

	for _, cfg := range configs {
		tok, err := Parse(makeTestTokenizerJSON(t, true, cfg.pattern))
		if err != nil {
			t.Fatalf("Parse(%s): %v", cfg.name, err)
		}
		for _, tc := range cases {
			ids := tok.Encode(tc.text)
			got := tok.Decode(ids, false)
			if got != tc.text {
				t.Errorf("%s/%s: round-trip mismatch:\ngot  %q\nwant %q\nids=%v", cfg.name, tc.name, got, tc.text, ids)
			}
		}
	}
}

func TestStreamDecoderMultiByteUTF8(t *testing.T) {
	tok, err := Parse(makeTestTokenizerJSON(t, true, llama3Pattern))
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}

	// Encode multi-byte UTF-8 text: since our test vocab has no multi-byte merges for
	// Polish letters or emoji, each UTF-8 byte becomes its own token!
	text := "<|im_start|>zażółć gęślą jaźń 🚀 end<|im_end|>"
	ids := tok.Encode(text)
	if len(ids) < 20 {
		t.Fatalf("expected byte-split tokens for multi-byte UTF-8, got only %d ids", len(ids))
	}

	sd := tok.NewStreamDecoder(true)
	var b strings.Builder
	for i, id := range ids {
		chunk := sd.Push(id)
		if strings.ContainsRune(chunk, '\uFFFD') {
			t.Fatalf("step %d (id=%d): StreamDecoder emitted spurious replacement rune in %q", i, id, chunk)
		}
		b.WriteString(chunk)
	}
	if tail := sd.Flush(); tail != "" {
		t.Fatalf("unexpected non-empty Flush() after complete UTF-8 stream: %q", tail)
	}
	want := "zażółć gęślą jaźń 🚀 end"
	if got := b.String(); got != want {
		t.Fatalf("streamed output = %q, want %q", got, want)
	}

	// Verify step-by-step holding of a 4-byte emoji (🚀 = F0 9F 9A 80).
	rocketBytes := []byte("🚀")
	if len(rocketBytes) != 4 {
		t.Fatalf("expected 4-byte UTF-8 emoji")
	}
	sd.Reset()
	for i := 0; i < 3; i++ {
		id, ok := tok.TokenToID(byteToUnicodeStr[rocketBytes[i]])
		if !ok {
			t.Fatalf("missing byte token 0x%02x", rocketBytes[i])
		}
		if chunk := sd.Push(id); chunk != "" {
			t.Fatalf("after byte %d/4 of emoji, expected empty chunk, got %q", i+1, chunk)
		}
	}
	lastID, _ := tok.TokenToID(byteToUnicodeStr[rocketBytes[3]])
	if chunk := sd.Push(lastID); chunk != "🚀" {
		t.Fatalf("after final byte of emoji, expected \"🚀\", got %q", chunk)
	}

	// Verify Flush emits replacement character only at EOS for genuinely truncated UTF-8.
	sd.Reset()
	b0ID, _ := tok.TokenToID(byteToUnicodeStr[rocketBytes[0]])
	b1ID, _ := tok.TokenToID(byteToUnicodeStr[rocketBytes[1]])
	if chunk := sd.Push(b0ID); chunk != "" {
		t.Fatalf("expected empty chunk on truncated prefix byte 0, got %q", chunk)
	}
	if chunk := sd.Push(b1ID); chunk != "" {
		t.Fatalf("expected empty chunk on truncated prefix byte 1, got %q", chunk)
	}
	if tail := sd.Flush(); tail == "" {
		t.Fatalf("expected non-empty Flush() for truncated UTF-8 at EOS")
	}
}

func TestLoadFromDiskAndOutOfRangeIDs(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "tokenizer.json")
	if err := os.WriteFile(p, makeTestTokenizerJSON(t, true, llama3Pattern), 0o600); err != nil {
		t.Fatalf("write tokenizer.json: %v", err)
	}
	tok, err := Load(p)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}

	helloID, _ := tok.TokenToID("Hello")
	// Out-of-range / negative IDs must not panic and are ignored cleanly during Decode & StreamDecoder.
	ids := []int32{-5, helloID, 999999}
	if got := tok.Decode(ids, false); got != "Hello" {
		t.Fatalf("Decode with out-of-range IDs = %q, want \"Hello\"", got)
	}
	sd := tok.NewStreamDecoder(false)
	var out string
	for _, id := range ids {
		out += sd.Push(id)
	}
	out += sd.Flush()
	if out != "Hello" {
		t.Fatalf("StreamDecoder with out-of-range IDs = %q, want \"Hello\"", out)
	}

	if _, err := Load(filepath.Join(dir, "missing.json")); err == nil {
		t.Fatalf("expected error loading missing file")
	}
}

func TestParseErrorHandling(t *testing.T) {
	cases := []struct {
		name string
		raw  string
	}{
		{"empty", ""},
		{"malformed_json", "{not json"},
		{"missing_model", `{"version":"1.0"}`},
		{"wrong_model_type", `{"model":{"type":"WordPiece","vocab":{"a":0}}}`},
		{"empty_vocab", `{"model":{"type":"BPE","vocab":{},"merges":[]}}`},
		{"negative_vocab_id", `{"model":{"type":"BPE","vocab":{"a":-1},"merges":[]}}`},
		{"invalid_merge_no_space", `{"model":{"type":"BPE","vocab":{"a":0},"merges":["ab"]}}`},
		{"invalid_merge_multi_space", `{"model":{"type":"BPE","vocab":{"a":0},"merges":["a b c"]}}`},
		{"invalid_merge_array_len", `{"model":{"type":"BPE","vocab":{"a":0},"merges":[["a","b","c"]]}}`},
		{"invalid_merge_empty_elem", `{"model":{"type":"BPE","vocab":{"a":0},"merges":[["a",""]]}}`},
		{"invalid_merge_number", `{"model":{"type":"BPE","vocab":{"a":0},"merges":[42]}}`},
		{"negative_added_id", `{"added_tokens":[{"id":-1,"content":"<x>"}],"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}`},
		{"empty_added_content", `{"added_tokens":[{"id":1,"content":""}],"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}`},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := Parse([]byte(tc.raw)); err == nil {
				t.Fatalf("expected error for %s, got nil", tc.name)
			}
		})
	}
}

func TestDigitsPreTokenizerSequence(t *testing.T) {
	sp := byteToUnicodeStr[' ']
	vocab := buildByteVocab(
		sp+sp, sp+sp+sp,
		"12", "123", "42",
		"fo", "foo", "ba", "bar",
	)
	merges := [][2]string{
		{sp, sp},
		{sp + sp, sp},
		{"1", "2"},
		{"12", "3"},
		{"4", "2"},
		{"f", "o"},
		{"fo", "o"},
		{"b", "a"},
		{"ba", "r"},
	}

	makeDoc := func(preTok any) *Tokenizer {
		t.Helper()
		raw, err := json.Marshal(map[string]any{
			"version":       "1.0",
			"pre_tokenizer": preTok,
			"model": map[string]any{
				"type":   "BPE",
				"vocab":  vocab,
				"merges": merges,
			},
		})
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		tok, err := Parse(raw)
		if err != nil {
			t.Fatalf("Parse: %v", err)
		}
		return tok
	}

	// 1) Sequence([Digits(individual_digits: true), ByteLevel(use_regex: true)])
	tokIndiv := makeDoc(map[string]any{
		"type": "Sequence",
		"pretokenizers": []any{
			map[string]any{"type": "Digits", "individual_digits": true},
			map[string]any{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
		},
	})
	indivCases := []struct {
		in   string
		want []string
	}{
		{"   123", []string{"   ", "1", "2", "3"}},
		{" 42", []string{" ", "4", "2"}},
		{"foo123bar", []string{"foo", "1", "2", "3", "bar"}},
	}
	for _, tc := range indivCases {
		if got := tokIndiv.preTokenizeSegment(tc.in); !reflect.DeepEqual(got, tc.want) {
			t.Fatalf("Digits(individual_digits:true) preTokenize(%q) = %q, want %q", tc.in, got, tc.want)
		}
		ids := tokIndiv.Encode(tc.in)
		if dec := tokIndiv.Decode(ids, false); dec != tc.in {
			t.Fatalf("Digits(individual_digits:true) round-trip(%q) = %q", tc.in, dec)
		}
	}
	// Verify exact token IDs for "   123": single merged 3-space token + 3 individual digit tokens.
	id3sp, _ := tokIndiv.TokenToID(sp + sp + sp)
	id1, _ := tokIndiv.TokenToID("1")
	id2, _ := tokIndiv.TokenToID("2")
	id3, _ := tokIndiv.TokenToID("3")
	if got := tokIndiv.Encode("   123"); !reflect.DeepEqual(got, []int32{id3sp, id1, id2, id3}) {
		t.Fatalf("Encode(\"   123\") with Digits(individual_digits:true) = %v, want [%d %d %d %d]", got, id3sp, id1, id2, id3)
	}

	// 2) Sequence([Digits(individual_digits: false), ByteLevel(use_regex: true)])
	tokGrouped := makeDoc(map[string]any{
		"type": "Sequence",
		"pretokenizers": []any{
			map[string]any{"type": "Digits", "individual_digits": false},
			map[string]any{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
		},
	})
	groupedCases := []struct {
		in   string
		want []string
	}{
		{"   123", []string{"   ", "123"}},
		{" 42", []string{" ", "42"}},
		{"foo123bar", []string{"foo", "123", "bar"}},
	}
	for _, tc := range groupedCases {
		if got := tokGrouped.preTokenizeSegment(tc.in); !reflect.DeepEqual(got, tc.want) {
			t.Fatalf("Digits(individual_digits:false) preTokenize(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
	id123, _ := tokGrouped.TokenToID("123")
	if got := tokGrouped.Encode("   123"); !reflect.DeepEqual(got, []int32{id3sp, id123}) {
		t.Fatalf("Encode(\"   123\") with Digits(individual_digits:false) = %v, want [%d %d]", got, id3sp, id123)
	}

	// 3) Sequence([Split(Regex: `\p{N}`), ByteLevel(use_regex: true)])
	tokSplitDigits := makeDoc(map[string]any{
		"type": "Sequence",
		"pretokenizers": []any{
			map[string]any{"type": "Split", "pattern": map[string]any{"Regex": `\p{N}`}, "behavior": "Isolated", "invert": false},
			map[string]any{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
		},
	})
	if got := tokSplitDigits.preTokenizeSegment("   123"); !reflect.DeepEqual(got, []string{"   ", "1", "2", "3"}) {
		t.Fatalf("Split(\\p{N})+ByteLevel preTokenize(\"   123\") = %q, want [\"   \" \"1\" \"2\" \"3\"]", got)
	}
}

func TestEdgeCasesPrefixSpaceAddedFlagsRepeatedMergeAndInvalidUTF8(t *testing.T) {
	sp := byteToUnicodeStr[' ']
	vocab := buildByteVocab("aa", sp+"H", sp+"Hi")
	raw, err := json.Marshal(map[string]any{
		"version": "1.0",
		"added_tokens": []any{
			map[string]any{"id": int32(len(vocab)), "content": "cat", "single_word": true, "special": false},
			map[string]any{"id": int32(len(vocab) + 1), "content": "<sep>", "lstrip": true, "rstrip": true, "special": true},
		},
		"pre_tokenizer": map[string]any{
			"type":             "ByteLevel",
			"add_prefix_space": true,
			"trim_offsets":     true,
			"use_regex":        true,
		},
		"model": map[string]any{
			"type":  "BPE",
			"vocab": vocab,
			"merges": []any{
				[]string{"a", "a"},
				[]string{sp, "H"},
				[]string{sp + "H", "i"},
			},
		},
	})
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	tok, err := Parse(raw)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}

	// add_prefix_space: "Hi" becomes " Hi" -> single merged token sp+"Hi", and " Hi" does not double-space.
	spHiID, _ := tok.TokenToID(sp + "Hi")
	if got := tok.Encode("Hi"); !reflect.DeepEqual(got, []int32{spHiID}) {
		t.Fatalf("add_prefix_space Encode(\"Hi\") = %v, want [%d]", got, spHiID)
	}
	if got := tok.Encode(" Hi"); !reflect.DeepEqual(got, []int32{spHiID}) {
		t.Fatalf("add_prefix_space Encode(\" Hi\") = %v, want [%d]", got, spHiID)
	}

	// Repeated "aaaa" with single merge ("a","a") -> ["aa", "aa"] (plus leading space from add_prefix_space).
	aaID, _ := tok.TokenToID("aa")
	spID, _ := tok.TokenToID(sp)
	if got := tok.Encode(" aaaa"); !reflect.DeepEqual(got, []int32{spID, aaID, aaID}) {
		t.Fatalf("repeated merge Encode(\" aaaa\") = %v, want [%d %d %d]", got, spID, aaID, aaID)
	}

	// SingleWord added token "cat": matches standalone " cat!", must NOT match inside "scatter".
	catID, _ := tok.TokenToID("cat")
	catIDs := tok.Encode(" cat!")
	foundCat := false
	for _, id := range catIDs {
		if id == catID {
			foundCat = true
		}
	}
	if !foundCat {
		t.Fatalf("expected SingleWord \"cat\" to match in \" cat!\", got %v", catIDs)
	}
	for _, id := range tok.Encode("scatter") {
		if id == catID {
			t.Fatalf("SingleWord \"cat\" must not match inside \"scatter\"")
		}
	}

	// LStrip + RStrip on "<sep>" trims surrounding spaces.
	sepID, _ := tok.TokenToID("<sep>")
	sepIDs := tok.Encode("Hi   <sep>   Hi")
	if !reflect.DeepEqual(sepIDs, []int32{spHiID, sepID, spHiID}) {
		t.Fatalf("LStrip/RStrip Encode(\"Hi   <sep>   Hi\") = %v, want [%d %d %d]", sepIDs, spHiID, sepID, spHiID)
	}

	// Invalid UTF-8 bytes in StreamDecoder must emit replacement runes promptly without stalling
	// and must still decode subsequent valid UTF-8 cleanly.
	sd := tok.NewStreamDecoder(false)
	ffID, _ := tok.TokenToID(byteToUnicodeStr[0xFF])
	f0ID, _ := tok.TokenToID(byteToUnicodeStr[0xF0])
	spByteID, _ := tok.TokenToID(byteToUnicodeStr[0x20])
	x80ID, _ := tok.TokenToID(byteToUnicodeStr[0x80])
	okByteID, _ := tok.TokenToID(byteToUnicodeStr['!'])

	if got := sd.Push(ffID); got != "\uFFFD" {
		t.Fatalf("StreamDecoder invalid lead 0xFF = %q, want U+FFFD", got)
	}
	// 0xF0 is a valid 4-byte prefix (held), then 0x20 invalidates it -> emits U+FFFD + " ".
	if got := sd.Push(f0ID); got != "" {
		t.Fatalf("StreamDecoder 0xF0 prefix = %q, want empty", got)
	}
	if got := sd.Push(spByteID); got != "\uFFFD " {
		t.Fatalf("StreamDecoder 0xF0 0x20 = %q, want \"\\uFFFD \"", got)
	}
	// Overlong 0xF0 0x80 -> emits two U+FFFD immediately, then valid '!' decodes cleanly.
	if got := sd.Push(f0ID); got != "" {
		t.Fatalf("StreamDecoder 0xF0 prefix = %q, want empty", got)
	}
	if got := sd.Push(x80ID); got != "\uFFFD\uFFFD" {
		t.Fatalf("StreamDecoder overlong 0xF0 0x80 = %q, want \"\\uFFFD\\uFFFD\"", got)
	}
	if got := sd.Push(okByteID); got != "!" {
		t.Fatalf("StreamDecoder recovery '!' = %q, want \"!\"", got)
	}
	if tail := sd.Flush(); tail != "" {
		t.Fatalf("expected empty Flush after recovery, got %q", tail)
	}
}

func TestNormalizeNFC(t *testing.T) {
	cases := []struct {
		name string
		in   string
		want string
	}{
		{"ascii_fast_path", "Hello, world! 12345", "Hello, world! 12345"},
		{"latin_nfd_to_nfc", "cafe\u0301 re\u0301sume\u0301 nai\u0308ve u\u0308ber", "café résumé naïve über"},
		{"canonical_reordering_and_compose", "a\u0323\u0302 a\u0302\u0323", "\u1ead \u1ead"},
		{"multi_combining_compose", "a\u0308\u0304", "\u01df"},
		{"blocked_same_ccc", "a\u030d\u0301", "a\u030d\u0301"},
		{"hangul_lv_blocked_by_combining", "\u1100\u0301\u1161", "\u1100\u0301\u1161"},
		{"hangul_lvt_blocked_by_combining", "\uac00\u0301\u11a8", "\uac00\u0301\u11a8"},
		{"composition_exclusion_devanagari", "\u0958", "\u0915\u093c"},
		{"equal_ccc_order_preserved_1", "a\u030d\u030e", "a\u030d\u030e"},
		{"equal_ccc_order_preserved_2", "a\u030e\u030d", "a\u030e\u030d"},
		{"non_starter_before_starter", "\u0301a\u0300", "\u0301\u00e0"},
		{"singleton_angstrom_ohm", "\u212b \u2126", "\u00c5 \u03a9"},
		{"cjk_compat_singleton", "\uf900", "\u8c48"},
		{"hangul_jamo_lvt", "\u1112\u1161\u11ab\u1100\u1173\u11af", "한글"},
		{"hangul_lv_plus_t", "\uac00\u11a8 \u1100\u1161\u11a8", "각 각"},
		{"already_nfc_multilingual", "你好世界 こんにちは 한국어 🚀", "你好世界 こんにちは 한국어 🚀"},
		{"invalid_utf8_preserved", "cafe\u0301\xffre\u0301", "café\xffré"},
	}
	for _, tc := range cases {
		got := normalizeNFCPreservingInvalidUTF8(tc.in)
		if got != tc.want {
			t.Errorf("[%s] normalizeNFC(%q) = %q (%x), want %q (%x)", tc.name, tc.in, got, []byte(got), tc.want, []byte(tc.want))
		}
	}
}

func TestQwen25NFCNormalizerAndPreTokenizer(t *testing.T) {
	// Build a Qwen2.5-style tokenizer with NFC normalizer (both direct and Sequence).
	byteEncode := func(s string) string {
		var sb strings.Builder
		for i := 0; i < len(s); i++ {
			sb.WriteString(byteToUnicodeStr[s[i]])
		}
		return sb.String()
	}

	eAcute := byteEncode("é")
	cafe := byteEncode("café")
	hangulHan := byteEncode("한")
	vocab := buildByteVocab(
		"ca", "caf", eAcute, cafe,
		hangulHan,
		"'T", "'t", "DON", "don",
	)
	eBytes := []byte("é")
	hanBytes := []byte("한")
	merges := [][2]string{
		{"c", "a"},
		{"ca", "f"},
		{byteToUnicodeStr[eBytes[0]], byteToUnicodeStr[eBytes[1]]},
		{"caf", eAcute},
		{byteToUnicodeStr[hanBytes[0]], byteToUnicodeStr[hanBytes[1]]},
		{byteToUnicodeStr[hanBytes[0]] + byteToUnicodeStr[hanBytes[1]], byteToUnicodeStr[hanBytes[2]]},
		{"'", "T"},
		{"'", "t"},
		{"D", "O"},
		{"DO", "N"},
		{"d", "o"},
		{"do", "n"},
	}
	// Ensure intermediate merge tokens exist in vocab.
	vocab[byteToUnicodeStr[hanBytes[0]]+byteToUnicodeStr[hanBytes[1]]] = int32(len(vocab))
	vocab["DO"] = int32(len(vocab))
	vocab["do"] = int32(len(vocab))

	makeQwen := func(norm any) *Tokenizer {
		t.Helper()
		base := int32(len(vocab))
		raw, err := json.Marshal(map[string]any{
			"version": "1.0",
			"added_tokens": []any{
				map[string]any{"id": base, "content": "<|endoftext|>", "normalized": false, "special": true},
				map[string]any{"id": base + 1, "content": "<|im_start|>", "normalized": false, "special": true},
				map[string]any{"id": base + 2, "content": "<|im_end|>", "normalized": false, "special": true},
			},
			"normalizer": norm,
			"pre_tokenizer": map[string]any{
				"type": "Sequence",
				"pretokenizers": []any{
					map[string]any{
						"type":     "Split",
						"pattern":  map[string]any{"Regex": qwen25Pattern},
						"behavior": "Isolated",
						"invert":   false,
					},
					map[string]any{
						"type":             "ByteLevel",
						"add_prefix_space": false,
						"trim_offsets":     false,
						"use_regex":        false,
					},
				},
			},
			"model": map[string]any{
				"type":   "BPE",
				"vocab":  vocab,
				"merges": merges,
			},
		})
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		tok, err := Parse(raw)
		if err != nil {
			t.Fatalf("Parse: %v", err)
		}
		return tok
	}

	tokDirect := makeQwen(map[string]any{"type": "NFC"})
	tokSeq := makeQwen(map[string]any{
		"type":        "Sequence",
		"normalizers": []any{map[string]any{"type": "NFC"}},
	})
	tokNone := makeQwen(nil)

	cafeID, _ := tokDirect.TokenToID(cafe)
	hanID, _ := tokDirect.TokenToID(hangulHan)
	imStart, _ := tokDirect.TokenToID("<|im_start|>")
	imEnd, _ := tokDirect.TokenToID("<|im_end|>")

	for _, tok := range []*Tokenizer{tokDirect, tokSeq} {
		// NFD "cafe\u0301" must normalize to NFC "café" and match the single merged token.
		if got := tok.Encode("cafe\u0301"); !reflect.DeepEqual(got, []int32{cafeID}) {
			t.Fatalf("NFC Encode(\"cafe\\u0301\") = %v, want [%d]", got, cafeID)
		}
		if !reflect.DeepEqual(tok.Encode("cafe\u0301"), tok.Encode("café")) {
			t.Fatalf("NFC must make NFD and NFC encodings identical")
		}
		// Hangul Jamo NFD -> NFC single syllable token.
		if got := tok.Encode("\u1112\u1161\u11ab"); !reflect.DeepEqual(got, []int32{hanID}) {
			t.Fatalf("NFC Encode(Hangul NFD) = %v, want [%d]", got, hanID)
		}
		// Special tokens stay intact around NFC-normalized segments.
		gotChat := tok.Encode("<|im_start|>cafe\u0301<|im_end|>")
		wantChat := []int32{imStart, cafeID, imEnd}
		if !reflect.DeepEqual(gotChat, wantChat) {
			t.Fatalf("NFC Encode(ChatML+NFD) = %v, want %v", gotChat, wantChat)
		}
		if dec := tok.Decode(gotChat, true); dec != "café" {
			t.Fatalf("Decode(skipSpecial=true) = %q, want \"café\"", dec)
		}
		// Case-insensitive contraction + single-digit split.
		gotPre := tok.preTokenizeSegment("DON'T 2026")
		wantPre := []string{"DON", "'T", " ", "2", "0", "2", "6"}
		if !reflect.DeepEqual(gotPre, wantPre) {
			t.Fatalf("Qwen2.5 preTokenize(\"DON'T 2026\") = %q, want %q", gotPre, wantPre)
		}
	}

	// Without NFC normalizer, NFD "cafe\u0301" must NOT merge into NFC "café".
	if got := tokNone.Encode("cafe\u0301"); reflect.DeepEqual(got, []int32{cafeID}) {
		t.Fatalf("nil normalizer unexpectedly NFC-normalized \"cafe\\u0301\"")
	}
}

func TestParseNormalizerValidation(t *testing.T) {
	vocab := buildByteVocab()
	buildJSON := func(norm any, includeNorm bool) []byte {
		t.Helper()
		doc := map[string]any{
			"version": "1.0",
			"model": map[string]any{
				"type":   "BPE",
				"vocab":  vocab,
				"merges": []any{},
			},
		}
		if includeNorm {
			doc["normalizer"] = norm
		}
		raw, err := json.Marshal(doc)
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		return raw
	}

	validCases := []struct {
		name        string
		includeNorm bool
		norm        any
		wantNFC     bool
	}{
		{"omitted", false, nil, false},
		{"null", true, nil, false},
		{"nfc", true, map[string]any{"type": "NFC"}, true},
		{"empty_sequence", true, map[string]any{"type": "Sequence", "normalizers": []any{}}, false},
		{"standalone_prepend", true, map[string]any{"type": "Prepend", "prepend": "▁"}, false},
		{"standalone_replace", true, map[string]any{"type": "Replace", "pattern": map[string]any{"String": " "}, "content": "▁"}, false},
		{"sentencepiece_sequence_with_nfc", true, map[string]any{
			"type": "Sequence",
			"normalizers": []any{
				map[string]any{"type": "NFC"},
				map[string]any{"type": "Prepend", "prepend": "▁"},
				map[string]any{"type": "Replace", "pattern": map[string]any{"String": " "}, "content": "▁"},
			},
		}, true},
		{"nested_sequence_nfc", true, map[string]any{
			"type": "Sequence",
			"normalizers": []any{
				map[string]any{
					"type":        "Sequence",
					"normalizers": []any{map[string]any{"type": "NFC"}},
				},
			},
		}, true},
	}
	for _, tc := range validCases {
		t.Run("valid_"+tc.name, func(t *testing.T) {
			tok, err := Parse(buildJSON(tc.norm, tc.includeNorm))
			if err != nil {
				t.Fatalf("Parse(%s): unexpected error: %v", tc.name, err)
			}
			if tok.normalizerNFC != tc.wantNFC {
				t.Fatalf("Parse(%s): normalizerNFC = %v, want %v", tc.name, tok.normalizerNFC, tc.wantNFC)
			}
		})
	}

	invalidCases := []struct {
		name    string
		norm    any
		wantSub string
	}{
		{"standalone_lowercase", map[string]any{"type": "Lowercase"}, `"Lowercase"`},
		{"standalone_nfd", map[string]any{"type": "NFD"}, `"NFD"`},
		{"standalone_nfkc", map[string]any{"type": "NFKC"}, `"NFKC"`},
		{"standalone_nfkd", map[string]any{"type": "NFKD"}, `"NFKD"`},
		{"replace_regex_pattern", map[string]any{"type": "Replace", "pattern": map[string]any{"Regex": `\s+`}, "content": " "}, `regex`},
		{"replace_empty_string_pattern", map[string]any{"type": "Replace", "pattern": map[string]any{"String": ""}, "content": "x"}, `non-empty`},
		{"replace_missing_pattern", map[string]any{"type": "Replace", "content": "x"}, `missing pattern`},
		{"missing_type", map[string]any{}, `unsupported normalizer type ""`},
		{"sequence_nfc_then_lowercase", map[string]any{
			"type": "Sequence",
			"normalizers": []any{
				map[string]any{"type": "NFC"},
				map[string]any{"type": "Lowercase"},
			},
		}, `"Lowercase"`},
		{"sequence_lowercase_then_nfc", map[string]any{
			"type": "Sequence",
			"normalizers": []any{
				map[string]any{"type": "Lowercase"},
				map[string]any{"type": "NFC"},
			},
		}, `"Lowercase"`},
		{"nested_sequence_with_nfd", map[string]any{
			"type": "Sequence",
			"normalizers": []any{
				map[string]any{
					"type": "Sequence",
					"normalizers": []any{
						map[string]any{"type": "NFC"},
						map[string]any{"type": "NFD"},
					},
				},
			},
		}, `"NFD"`},
	}
	for _, tc := range invalidCases {
		t.Run("reject_"+tc.name, func(t *testing.T) {
			_, err := Parse(buildJSON(tc.norm, true))
			if err == nil {
				t.Fatalf("Parse(%s): expected error for unsupported normalizer, got nil", tc.name)
			}
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("Parse(%s): error %q does not mention %q", tc.name, err.Error(), tc.wantSub)
			}
		})
	}
}

func makeSentencePieceTestTokenizer(t *testing.T, pairMerges bool, withNFC bool, useMetaspace bool) *Tokenizer {
	t.Helper()
	vocab := map[string]int32{
		"<unk>": 0,
		"<s>":   1,
		"</s>":  2,
	}
	nextID := int32(3)
	for b := 0; b < 256; b++ {
		vocab[byteFallbackStr[b]] = nextID
		nextID++
	}
	baseTokens := []string{
		"▁",
		"H", "e", "l", "o", "w", "r", "d", "c", "a", "f", "é", ",", "!", "?", ".", "1", "2", "3", "0", "'", "s",
		"He", "ll", "lo", "Hel", "Hell", "Hello",
		"▁H", "▁He", "▁Hel", "▁Hell", "▁Hello",
		"▁w", "▁wo", "▁wor", "▁worl", "▁world",
		"▁c", "▁ca", "▁caf", "▁café",
		"▁1", "▁12", "▁123",
	}
	for _, tok := range baseTokens {
		if _, ok := vocab[tok]; !ok {
			vocab[tok] = nextID
			nextID++
		}
	}

	mergePairs := [][2]string{
		{"▁", "H"},
		{"▁H", "e"},
		{"▁He", "l"},
		{"▁Hel", "l"},
		{"▁Hell", "o"},
		{"▁", "w"},
		{"▁w", "o"},
		{"▁wo", "r"},
		{"▁wor", "l"},
		{"▁worl", "d"},
		{"▁", "c"},
		{"▁c", "a"},
		{"▁ca", "f"},
		{"▁caf", "é"},
		{"▁", "1"},
		{"▁1", "2"},
		{"▁12", "3"},
	}

	var merges any
	if pairMerges {
		merges = mergePairs
	} else {
		strMerges := make([]string, len(mergePairs))
		for i, p := range mergePairs {
			strMerges[i] = p[0] + " " + p[1]
		}
		merges = strMerges
	}

	var normalizer any
	var preTok any
	if useMetaspace {
		if withNFC {
			normalizer = map[string]any{"type": "NFC"}
		}
		preTok = map[string]any{
			"type":           "Metaspace",
			"replacement":    "▁",
			"prepend_scheme": "always",
		}
	} else {
		norms := []any{}
		if withNFC {
			norms = append(norms, map[string]any{"type": "NFC"})
		}
		norms = append(norms,
			map[string]any{"type": "Prepend", "prepend": "▁"},
			map[string]any{"type": "Replace", "pattern": map[string]any{"String": " "}, "content": "▁"},
		)
		normalizer = map[string]any{
			"type":        "Sequence",
			"normalizers": norms,
		}
		preTok = nil
	}

	doc := map[string]any{
		"version": "1.0",
		"added_tokens": []any{
			map[string]any{"id": int32(0), "content": "<unk>", "normalized": false, "special": true},
			map[string]any{"id": int32(1), "content": "<s>", "normalized": false, "special": true},
			map[string]any{"id": int32(2), "content": "</s>", "normalized": false, "special": true},
		},
		"normalizer":    normalizer,
		"pre_tokenizer": preTok,
		"decoder": map[string]any{
			"type": "Sequence",
			"decoders": []any{
				map[string]any{"type": "Replace", "pattern": map[string]any{"String": "▁"}, "content": " "},
				map[string]any{"type": "ByteFallback"},
				map[string]any{"type": "Fuse"},
				map[string]any{"type": "Strip", "content": " ", "start": 1, "stop": 0},
			},
		},
		"model": map[string]any{
			"type":          "BPE",
			"unk_token":     "<unk>",
			"fuse_unk":      true,
			"byte_fallback": true,
			"vocab":         vocab,
			"merges":        merges,
		},
	}

	raw, err := json.Marshal(doc)
	if err != nil {
		t.Fatalf("marshal sentencepiece tokenizer: %v", err)
	}
	tok, err := Parse(raw)
	if err != nil {
		t.Fatalf("Parse sentencepiece tokenizer: %v", err)
	}
	return tok
}

func TestSentencePieceBPEEncodeDecodeAndStream(t *testing.T) {
	tokStr := makeSentencePieceTestTokenizer(t, false, false, false)
	tokArr := makeSentencePieceTestTokenizer(t, true, false, false)
	tokNFC := makeSentencePieceTestTokenizer(t, false, true, false)
	tokMeta := makeSentencePieceTestTokenizer(t, false, false, true)

	// String vs array merges must produce identical encodings.
	samples := []string{
		"Hello, world!",
		"Hello world 123",
		"café",
		"Hello 🚀🌍😀!",
		"line1\nline2\t!",
		" ",
		"  Hello  ",
		"😀",
	}
	for _, s := range samples {
		ids1 := tokStr.Encode(s)
		ids2 := tokArr.Encode(s)
		if !reflect.DeepEqual(ids1, ids2) {
			t.Fatalf("SentencePiece merge format mismatch on %q: %v vs %v", s, ids1, ids2)
		}
		if got := tokStr.Decode(ids1, true); got != s {
			t.Fatalf("SentencePiece Decode(%q) = %q (ids=%v)", s, got, ids1)
		}
		// StreamDecoder must match Decode identically, with zero U+FFFD on valid UTF-8.
		sd := tokStr.NewStreamDecoder(true)
		var streamed strings.Builder
		for _, id := range ids1 {
			chunk := sd.Push(id)
			if strings.ContainsRune(chunk, '\uFFFD') {
				t.Fatalf("StreamDecoder emitted replacement rune on %q (id=%d, chunk=%q)", s, id, chunk)
			}
			streamed.WriteString(chunk)
		}
		streamed.WriteString(sd.Flush())
		if streamed.String() != s {
			t.Fatalf("StreamDecoder(%q) = %q, want %q", s, streamed.String(), s)
		}
		// Metaspace round-trip on non-empty words.
		if s != " " && s != "  Hello  " {
			mIDs := tokMeta.Encode(s)
			if got := tokMeta.Decode(mIDs, true); got != s {
				t.Fatalf("Metaspace round-trip(%q) = %q (ids=%v)", s, got, mIDs)
			}
		}
	}

	// Verify exact byte fallback tokens for 4-byte emoji "😀" (F0 9F 98 80).
	emojiIDs := tokStr.Encode("😀")
	spID, _ := tokStr.TokenToID("▁")
	b0, _ := tokStr.TokenToID("<0xF0>")
	b1, _ := tokStr.TokenToID("<0x9F>")
	b2, _ := tokStr.TokenToID("<0x98>")
	b3, _ := tokStr.TokenToID("<0x80>")
	wantEmojiIDs := []int32{spID, b0, b1, b2, b3}
	if !reflect.DeepEqual(emojiIDs, wantEmojiIDs) {
		t.Fatalf("Encode(\"😀\") = %v, want %v", emojiIDs, wantEmojiIDs)
	}

	// Verify streaming UTF-8 assembly across <0xF0><0x9F><0x98><0x80> preceded by <s> and ▁.
	sd := tokStr.NewStreamDecoder(true)
	if c := sd.Push(1); c != "" { // <s> skipped
		t.Fatalf("Push(<s>) = %q, want empty", c)
	}
	if c := sd.Push(spID); c != "" { // leading space stripped by Strip(start=1)
		t.Fatalf("Push(▁) = %q, want empty", c)
	}
	for i, bid := range []int32{b0, b1, b2} {
		if c := sd.Push(bid); c != "" {
			t.Fatalf("Push(byte %d) = %q, want empty while UTF-8 incomplete", i, c)
		}
	}
	if c := sd.Push(b3); c != "😀" {
		t.Fatalf("Push(byte 3) = %q, want \"😀\"", c)
	}
	if c := sd.Push(2); c != "" { // </s> skipped
		t.Fatalf("Push(</s>) = %q, want empty", c)
	}
	if c := sd.Flush(); c != "" {
		t.Fatalf("Flush() = %q, want empty", c)
	}

	// Verify Reset restores Strip(start=1) state cleanly.
	sd.Reset()
	helloID, _ := tokStr.TokenToID("▁Hello")
	if c := sd.Push(helloID); c != "Hello" {
		t.Fatalf("after Reset, Push(▁Hello) = %q, want \"Hello\"", c)
	}

	// Special tokens: skipSpecial=true vs skipSpecial=false.
	spText := "<s>Hello, world!</s>"
	spEnc := tokStr.Encode(spText)
	if spEnc[0] != 1 || spEnc[len(spEnc)-1] != 2 {
		t.Fatalf("Encode(%q) = %v, want leading 1 and trailing 2", spText, spEnc)
	}
	if got := tokStr.Decode(spEnc, true); got != "Hello, world!" {
		t.Fatalf("Decode(skipSpecial=true) = %q, want \"Hello, world!\"", got)
	}
	if got := tokStr.Decode(spEnc, false); got != "<s> Hello, world!</s>" {
		t.Fatalf("Decode(skipSpecial=false) = %q, want \"<s> Hello, world!</s>\"", got)
	}

	// NFC + SentencePiece Sequence: NFD "cafe\u0301" normalizes to NFC "café" -> single merged token ▁café.
	cafeID, _ := tokNFC.TokenToID("▁café")
	if got := tokNFC.Encode("cafe\u0301"); !reflect.DeepEqual(got, []int32{cafeID}) {
		t.Fatalf("NFC+SP Encode(\"cafe\\u0301\") = %v, want [%d]", got, cafeID)
	}
}

func TestPreTokenizerAndDecoderFailClosedValidation(t *testing.T) {
	vocab := buildByteVocab()
	makeRaw := func(extra map[string]any) []byte {
		t.Helper()
		doc := map[string]any{
			"version": "1.0",
			"model": map[string]any{
				"type":   "BPE",
				"vocab":  vocab,
				"merges": []any{},
			},
		}
		for k, v := range extra {
			doc[k] = v
		}
		raw, err := json.Marshal(doc)
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		return raw
	}

	rejectCases := []struct {
		name    string
		extra   map[string]any
		wantSub string
	}{
		{
			name:    "unsupported_pre_tokenizer",
			extra:   map[string]any{"pre_tokenizer": map[string]any{"type": "Whitespace"}},
			wantSub: `"Whitespace"`,
		},
		{
			name: "unsupported_nested_pre_tokenizer",
			extra: map[string]any{"pre_tokenizer": map[string]any{
				"type":          "Sequence",
				"pretokenizers": []any{map[string]any{"type": "BertPreTokenizer"}},
			}},
			wantSub: `"BertPreTokenizer"`,
		},
		{
			name: "invalid_metaspace_prepend_scheme",
			extra: map[string]any{"pre_tokenizer": map[string]any{
				"type":           "Metaspace",
				"prepend_scheme": "sometimes",
			}},
			wantSub: `"sometimes"`,
		},
		{
			name:    "unsupported_decoder",
			extra:   map[string]any{"decoder": map[string]any{"type": "WordPiece"}},
			wantSub: `"WordPiece"`,
		},
		{
			name: "unsupported_nested_decoder",
			extra: map[string]any{"decoder": map[string]any{
				"type":     "Sequence",
				"decoders": []any{map[string]any{"type": "ByteFallback"}, map[string]any{"type": "CTC"}},
			}},
			wantSub: `"CTC"`,
		},
		{
			name: "decoder_replace_regex",
			extra: map[string]any{"decoder": map[string]any{
				"type":    "Replace",
				"pattern": map[string]any{"Regex": "▁+"},
				"content": " ",
			}},
			wantSub: `regex`,
		},
		{
			name: "decoder_strip_negative",
			extra: map[string]any{"decoder": map[string]any{
				"type":    "Strip",
				"content": " ",
				"start":   -1,
				"stop":    0,
			}},
			wantSub: `non-negative`,
		},
	}

	for _, tc := range rejectCases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Parse(makeRaw(tc.extra))
			if err == nil {
				t.Fatalf("Parse(%s): expected error, got nil", tc.name)
			}
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("Parse(%s): error %q does not contain %q", tc.name, err.Error(), tc.wantSub)
			}
		})
	}
}

func TestStripDecoderPerTokenAndEdgeCases(t *testing.T) {
	// 1. Direct unit coverage of applyStripString edge cases (stop > 0, start > len, stop > len, multi-byte, empty).
	directCases := []struct {
		name string
		in   string
		rule stripRule
		want string
	}{
		{"start_only", "  hi  ", stripRule{content: " ", start: 1, stop: 0}, " hi  "},
		{"stop_only", "  hi  ", stripRule{content: " ", start: 0, stop: 1}, "  hi "},
		{"both_start_stop", "  hi  ", stripRule{content: " ", start: 1, stop: 2}, " hi"},
		{"start_gt_len", "   ", stripRule{content: " ", start: 10, stop: 0}, ""},
		{"stop_gt_len", "   ", stripRule{content: " ", start: 0, stop: 10}, ""},
		{"start_and_stop_gt_len", "  a  ", stripRule{content: " ", start: 10, stop: 10}, "a"},
		{"start_and_stop_gt_len_all_content", "  ", stripRule{content: " ", start: 5, stop: 5}, ""},
		{"multibyte_content", "▁▁ok▁▁▁", stripRule{content: "▁", start: 1, stop: 2}, "▁ok▁"},
		{"empty_content_noop", "  hi  ", stripRule{content: "", start: 2, stop: 2}, "  hi  "},
	}
	for _, tc := range directCases {
		if got := applyStripString(tc.in, tc.rule); got != tc.want {
			t.Errorf("applyStripString(%s: %q, %+v) = %q, want %q", tc.name, tc.in, tc.rule, got, tc.want)
		}
	}

	makeTok := func(decoder any) *Tokenizer {
		t.Helper()
		doc := map[string]any{
			"version":       "1.0",
			"normalizer":    nil,
			"pre_tokenizer": nil,
			"decoder":       decoder,
			"model": map[string]any{
				"type": "BPE",
				"vocab": map[string]int32{
					"  hi  ":  0,
					" world ": 1,
					"   ":     2,
					"!":       3,
					"a ":      4,
				},
				"merges": []any{},
			},
		}
		raw, err := json.Marshal(doc)
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		tok, err := Parse(raw)
		if err != nil {
			t.Fatalf("Parse: %v", err)
		}
		return tok
	}

	streamDecode := func(tok *Tokenizer, ids []int32) string {
		sd := tok.NewStreamDecoder(true)
		var sb strings.Builder
		for _, id := range ids {
			sb.WriteString(sd.Push(id))
		}
		sb.WriteString(sd.Flush())
		return sb.String()
	}

	// 2. Per-token Strip decoder WITHOUT prior Fuse (exercises cfg.stripPerTok -> applyStripString).
	perTok := makeTok(map[string]any{"type": "Strip", "content": " ", "start": 1, "stop": 1})
	if len(perTok.dec.stripPerTok) != 1 || len(perTok.dec.stripStream) != 0 {
		t.Fatalf("expected stripPerTok=1 stripStream=0, got %d/%d", len(perTok.dec.stripPerTok), len(perTok.dec.stripStream))
	}
	// Each token loses at most 1 leading and 1 trailing space:
	// "  hi  " -> " hi ", " world " -> "world", "   " -> " ", "!" -> "!"
	perTokIDs := []int32{0, 1, 2, 3}
	wantPerTok := " hi world !"
	if got := perTok.Decode(perTokIDs, true); got != wantPerTok {
		t.Fatalf("per-token Strip Decode = %q, want %q", got, wantPerTok)
	}
	if got := streamDecode(perTok, perTokIDs); got != wantPerTok {
		t.Fatalf("per-token Strip StreamDecoder = %q, want %q", got, wantPerTok)
	}

	// Per-token Strip with start > len and stop > len (no Fuse).
	perTokOver := makeTok(map[string]any{"type": "Strip", "content": " ", "start": 10, "stop": 10})
	if got := perTokOver.Decode([]int32{0, 2, 1, 3}, true); got != "hiworld!" {
		t.Fatalf("per-token Strip(start=10,stop=10) Decode = %q, want %q", got, "hiworld!")
	}

	// 3. Stream Strip decoder WITH prior Fuse (stop > 0, start > len, stop > len).
	streamTok := makeTok(map[string]any{
		"type": "Sequence",
		"decoders": []any{
			map[string]any{"type": "Fuse"},
			map[string]any{"type": "Strip", "content": " ", "start": 1, "stop": 2},
		},
	})
	if len(streamTok.dec.stripStream) != 1 || len(streamTok.dec.stripPerTok) != 0 {
		t.Fatalf("expected stripStream=1 stripPerTok=0, got %d/%d", len(streamTok.dec.stripStream), len(streamTok.dec.stripPerTok))
	}
	// Concatenated: "  hi  " + "   " = "  hi     " -> strip 1 leading, 2 trailing -> " hi   "
	if got := streamTok.Decode([]int32{0, 2}, true); got != " hi   " {
		t.Fatalf("Fuse+Strip(1,2) Decode = %q, want %q", got, " hi   ")
	}
	// Verify holdback + Flush + Reset on stream Strip with stop > 0.
	sd := streamTok.NewStreamDecoder(true)
	c0 := sd.Push(4) // "a " (len 2 <= holdBackBytes=2 -> held back)
	if c0 != "" {
		t.Fatalf("Fuse+Strip(1,2) Push(\"a \") = %q, want empty (held back)", c0)
	}
	if tail := sd.Flush(); tail != "a" {
		t.Fatalf("Fuse+Strip(1,2) Flush(\"a \") = %q, want \"a\" (stop > trailing spaces)", tail)
	}
	sd.Reset()
	if got := sd.Push(2) + sd.Flush(); got != "" {
		// "   " (3 spaces): start=1 strips 1 leading -> "  ", stop=2 strips 2 trailing -> ""
		t.Fatalf("Fuse+Strip(1,2) after Reset on \"   \" = %q, want empty", got)
	}

	// Fuse + Strip with start > len and stop > len on short stream.
	streamOver := makeTok(map[string]any{
		"type": "Sequence",
		"decoders": []any{
			map[string]any{"type": "Fuse"},
			map[string]any{"type": "Strip", "content": " ", "start": 10, "stop": 10},
		},
	})
	if got := streamOver.Decode([]int32{2}, true); got != "" {
		t.Fatalf("Fuse+Strip(10,10) on \"   \" = %q, want empty", got)
	}
	if got := streamOver.Decode([]int32{0}, true); got != "hi" {
		t.Fatalf("Fuse+Strip(10,10) on \"  hi  \" = %q, want \"hi\"", got)
	}
}

func TestRealMoonshineTokenizerIfPresent(t *testing.T) {
	paths := []string{
		"/tmp/m14_moonshine_hf/tiny/tokenizer.json",
		"/tmp/m14_moonshine_hf/base/tokenizer.json",
	}
	for _, p := range paths {
		if _, err := os.Stat(p); err != nil {
			t.Skipf("Moonshine tokenizer %q not present locally: %v", p, err)
		}
		tok, err := Load(p)
		if err != nil {
			t.Fatalf("Load(%q): %v", p, err)
		}
		if tok.VocabSize() != 32768 {
			t.Fatalf("%s VocabSize = %d, want 32768", p, tok.VocabSize())
		}
		if !tok.IsSpecial(0) || !tok.IsSpecial(1) || !tok.IsSpecial(2) {
			t.Fatalf("%s expected <unk>(0), <s>(1), </s>(2) to be special", p)
		}
		cases := []struct {
			text string
			want []int32
		}{
			{
				text: "And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.",
				want: []int32{1126, 577, 590, 10404, 23035, 29892, 2244, 451, 825, 596, 4234, 508, 437, 363, 366, 29892, 2244, 825, 366, 508, 437, 363, 596, 4234, 29889},
			},
			{
				text: "Hello, world! It's 2026: $3.14, 100% done (test).",
				want: []int32{15043, 29892, 3186, 29991, 739, 29915, 29879, 29871, 29906, 29900, 29906, 29953, 29901, 395, 29941, 29889, 29896, 29946, 29892, 29871, 29896, 29900, 29900, 29995, 2309, 313, 1688, 467},
			},
			{
				text: "café résumé naïve über Łódź",
				want: []int32{274, 28059, 6896, 398, 29948, 1055, 30085, 345, 2939, 14124, 4431, 30109},
			},
			{
				text: "Emoji: 🚀🌍😀!\nTab:\there.",
				want: []int32{2812, 29877, 2397, 29901, 29871, 243, 162, 157, 131, 31494, 243, 162, 155, 131, 29991, 13, 8863, 29901, 12, 4150, 29889},
			},
			{
				text: "1234567890",
				want: []int32{29871, 29896, 29906, 29941, 29946, 29945, 29953, 29955, 29947, 29929, 29900},
			},
		}
		for _, tc := range cases {
			ids := tok.Encode(tc.text)
			if !reflect.DeepEqual(ids, tc.want) {
				t.Fatalf("Encode(%q) = %v, want %v", tc.text, ids, tc.want)
			}
			dec := tok.Decode(ids, true)
			if dec != tc.text {
				t.Fatalf("Decode(Encode(%q)) = %q (ids=%v)", tc.text, dec, ids)
			}
			sd := tok.NewStreamDecoder(true)
			var sb strings.Builder
			for _, id := range ids {
				sb.WriteString(sd.Push(id))
			}
			sb.WriteString(sd.Flush())
			if sb.String() != tc.text {
				t.Fatalf("StreamDecoder(%q) = %q", tc.text, sb.String())
			}
		}
		// Special tokens round-trip check.
		withSpec := tok.Encode("<s>Hello world</s>")
		if withSpec[0] != 1 || withSpec[len(withSpec)-1] != 2 {
			t.Fatalf("special tokens not preserved: %v", withSpec)
		}
		if got := tok.Decode(withSpec, true); got != "Hello world" {
			t.Fatalf("Decode(<s>Hello world</s>, skipSpecial=true) = %q, want \"Hello world\"", got)
		}
	}
}
