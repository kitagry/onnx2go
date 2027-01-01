package main

import (
	"slices"
	"strings"
	"unicode/utf8"

	unorm "golang.org/x/text/unicode/norm"
)

// GoMLX normalizes at stream-safe boundaries, but HF orders marks across the entire sequence.
func normalizeLong(s string) string {
	if len(s) < 30 || unorm.NFC.QuickSpanString(s) == len(s) {
		return s
	}
	var out strings.Builder
	start, copied := 0, 0
	flush := func(i int) {
		if i-start >= 30 {
			out.WriteString(s[copied:start])
			out.WriteString(composeLong(s[start:i]))
			copied = i
		}
		start = i
	}
	for i := range s {
		if unorm.NFC.PropertiesString(s[i:]).BoundaryBefore() {
			flush(i)
		}
	}
	flush(len(s))
	if copied == 0 {
		return s
	}
	out.WriteString(s[copied:])
	return out.String()
}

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
