package tokenizer

import (
	"strings"
	"unicode/utf8"
)

const (
	hangulSBase  rune = 0xAC00
	hangulLBase  rune = 0x1100
	hangulVBase  rune = 0x1161
	hangulTBase  rune = 0x11A7
	hangulLCount rune = 19
	hangulVCount rune = 21
	hangulTCount rune = 28
	hangulNCount rune = hangulVCount * hangulTCount // 588
	hangulSCount rune = hangulLCount * hangulNCount // 11172
)

func lookupCCC(r rune) uint8 {
	if r < 0x0300 {
		return 0
	}
	lo, hi := 0, len(nfcCCCRanges)-1
	for lo <= hi {
		mid := (lo + hi) >> 1
		e := nfcCCCRanges[mid]
		if r < e.lo {
			hi = mid - 1
		} else if r > e.hi {
			lo = mid + 1
		} else {
			return e.ccc
		}
	}
	return 0
}

func lookupDecomp(r rune) (rune, rune, bool) {
	if r < 0x00C0 {
		return 0, 0, false
	}
	lo, hi := 0, len(nfcDecomps)-1
	for lo <= hi {
		mid := (lo + hi) >> 1
		e := nfcDecomps[mid]
		if r < e.src {
			hi = mid - 1
		} else if r > e.src {
			lo = mid + 1
		} else {
			return e.r1, e.r2, true
		}
	}
	return 0, 0, false
}

func lookupComp(a, b rune) (rune, bool) {
	lo, hi := 0, len(nfcComps)-1
	for lo <= hi {
		mid := (lo + hi) >> 1
		e := nfcComps[mid]
		if a < e.a || (a == e.a && b < e.b) {
			hi = mid - 1
		} else if a > e.a || (a == e.a && b > e.b) {
			lo = mid + 1
		} else {
			return e.c, true
		}
	}
	return 0, false
}

func appendCanonDecomp(dst []rune, r rune) []rune {
	if r >= hangulSBase && r < hangulSBase+hangulSCount {
		sIdx := r - hangulSBase
		l := hangulLBase + sIdx/hangulNCount
		v := hangulVBase + (sIdx%hangulNCount)/hangulTCount
		t := sIdx % hangulTCount
		dst = append(dst, l, v)
		if t > 0 {
			dst = append(dst, hangulTBase+t)
		}
		return dst
	}
	if r1, r2, ok := lookupDecomp(r); ok {
		dst = appendCanonDecomp(dst, r1)
		if r2 != 0 {
			dst = appendCanonDecomp(dst, r2)
		}
		return dst
	}
	return append(dst, r)
}

func composePair(a, b rune) (rune, bool) {
	// Hangul L + V -> LV syllable.
	if a >= hangulLBase && a < hangulLBase+hangulLCount &&
		b >= hangulVBase && b < hangulVBase+hangulVCount {
		lIdx := a - hangulLBase
		vIdx := b - hangulVBase
		return hangulSBase + (lIdx*hangulVCount+vIdx)*hangulTCount, true
	}
	// Hangul LV + T -> LVT syllable.
	if a >= hangulSBase && a < hangulSBase+hangulSCount &&
		(a-hangulSBase)%hangulTCount == 0 &&
		b > hangulTBase && b < hangulTBase+hangulTCount {
		return a + (b - hangulTBase), true
	}
	return lookupComp(a, b)
}

func isASCII(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] >= 0x80 {
			return false
		}
	}
	return true
}

// normalizeNFC converts a UTF-8 string to Unicode Normalization Form C (UAX #15).
// Pure-ASCII inputs return s unchanged with zero allocations.
func normalizeNFC(s string) string {
	if isASCII(s) {
		return s
	}

	// Step 1: Canonical decomposition (NFD).
	runes := make([]rune, 0, len(s))
	for _, r := range s {
		runes = appendCanonDecomp(runes, r)
	}

	// Step 2: Canonical Ordering Algorithm (stable insertion sort on runs with CCC > 0).
	for i := 0; i < len(runes); {
		if lookupCCC(runes[i]) == 0 {
			i++
			continue
		}
		start := i
		i++
		for i < len(runes) && lookupCCC(runes[i]) > 0 {
			i++
		}
		for j := start + 1; j < i; j++ {
			cur := runes[j]
			curCCC := lookupCCC(cur)
			k := j - 1
			for k >= start && lookupCCC(runes[k]) > curCCC {
				runes[k+1] = runes[k]
				k--
			}
			runes[k+1] = cur
		}
	}

	// Step 3: Canonical Composition.
	starterIdx := -1
	lastCCC := -1
	outLen := 0
	for _, ch := range runes {
		chCCC := int(lookupCCC(ch))
		if starterIdx >= 0 && (lastCCC < chCCC || lastCCC == 0) {
			if composed, ok := composePair(runes[starterIdx], ch); ok {
				runes[starterIdx] = composed
				continue
			}
		}
		if chCCC == 0 {
			starterIdx = outLen
			lastCCC = 0
		} else {
			lastCCC = chCCC
		}
		runes[outLen] = ch
		outLen++
	}
	runes = runes[:outLen]

	var sb strings.Builder
	sb.Grow(len(s))
	for _, r := range runes {
		sb.WriteRune(r)
	}
	return sb.String()
}

// normalizeNFCPreservingInvalidUTF8 applies NFC to valid UTF-8 spans while leaving
// any isolated invalid UTF-8 bytes untouched.
func normalizeNFCPreservingInvalidUTF8(s string) string {
	if isASCII(s) {
		return s
	}
	if utf8.ValidString(s) {
		return normalizeNFC(s)
	}
	var sb strings.Builder
	sb.Grow(len(s))
	start := 0
	for i := 0; i < len(s); {
		r, sz := utf8.DecodeRuneInString(s[i:])
		if r == utf8.RuneError && sz == 1 {
			if start < i {
				sb.WriteString(normalizeNFC(s[start:i]))
			}
			sb.WriteByte(s[i])
			i++
			start = i
			continue
		}
		i += sz
	}
	if start < len(s) {
		sb.WriteString(normalizeNFC(s[start:]))
	}
	return sb.String()
}
