package main

import (
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"

	unorm "golang.org/x/text/unicode/norm"
	"golang.org/x/text/unicode/rangetable"
)

// The pinned HF normalizer treats characters added after Unicode 9 as normalization boundaries.
var tokenizerRunes = rangetable.Assigned("9.0.0")

func tokenizerNFC(s string) string {
	if unorm.NFC.QuickSpanString(s) == len(s) {
		return s
	}
	var out strings.Builder
	start := 0
	flush := func(i int) {
		segment := s[start:i]
		if len(segment) < 30 {
			out.WriteString(unorm.NFC.String(segment))
		} else {
			out.WriteString(composeLong(segment))
		}
		start = i
	}
	for i, r := range s {
		if !unicode.Is(tokenizerRunes, r) {
			flush(i)
			out.WriteRune(r)
			start += utf8.RuneLen(r)
		} else if unorm.NFC.PropertiesString(s[i:]).BoundaryBefore() {
			flush(i)
		}
	}
	flush(len(s))
	return out.String()
}

// HF orders combining marks across the stream-safe boundaries used by x/text.
func composeLong(s string) string {
	type unit struct {
		r   rune
		ccc uint8
	}
	var chars []unit
	for _, r := range s {
		for _, d := range unorm.NFD.String(string(r)) {
			chars = append(chars, unit{d, unorm.NFD.PropertiesString(string(d)).CCC()})
		}
	}
	for i := 0; i < len(chars); {
		if chars[i].ccc == 0 {
			i++
			continue
		}
		j := i + 1
		for j < len(chars) && chars[j].ccc != 0 {
			j++
		}
		slices.SortStableFunc(chars[i:j], func(a, b unit) int { return int(a.ccc) - int(b.ccc) })
		i = j
	}
	out := make([]rune, 0, len(chars))
	starter := -1
	var last uint8
	for _, c := range chars {
		if starter >= 0 && (last == 0 || last < c.ccc) {
			pair := unorm.NFC.String(string(out[starter]) + string(c.r))
			if r, n := utf8.DecodeRuneInString(pair); n == len(pair) {
				out[starter] = r
				continue
			}
		}
		if c.ccc == 0 {
			starter = len(out)
		}
		last = c.ccc
		out = append(out, c.r)
	}
	return string(out)
}
