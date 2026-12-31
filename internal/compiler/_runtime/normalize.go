//go:build e5 || minilm

package main

import (
	"encoding/binary"
	"strings"
	"unicode/utf8"
)

func offset(unit uint32) uint32 { return (unit >> 10) << ((unit & 512) >> 6) }

func (t *Tokenizer) replacement(s string) (string, int) {
	size := binary.LittleEndian.Uint32(t.chars)
	trie := t.chars[4 : 4+size]
	data := t.chars[4+size:]
	index := offset(binary.LittleEndian.Uint32(trie))
	for i := 0; i < min(len(s), 5); i++ {
		index ^= uint32(s[i])
		unit := binary.LittleEndian.Uint32(trie[index*4:])
		if unit&0x800000ff != uint32(s[i]) {
			break
		}
		index ^= offset(unit)
		if unit&256 != 0 {
			start := binary.LittleEndian.Uint32(trie[index*4:]) & 0x7fffffff
			end := start
			for data[end] != 0 {
				end++
			}
			return string(data[start:end]), i + 1
		}
	}
	_, n := utf8.DecodeRuneInString(s)
	return s[:n], n
}
func (t *Tokenizer) text(s string, out []int64) []int64 {
	var b strings.Builder
	if miniLM {
		for len(s) > 0 {
			part, n := t.replacement(s)
			b.WriteString(part)
			s = s[n:]
		}
		for _, word := range strings.Fields(b.String()) {
			out = t.segment("▁"+word, out)
		}
		return out
	}
	space := false
	for len(s) > 0 {
		part, n := t.replacement(s)
		s = s[n:]
		for _, r := range part {
			if r == ' ' {
				if space {
					continue
				}
				space = true
				r = '▁'
			} else {
				space = false
			}
			if r == '▁' && b.Len() > 0 {
				out = t.segment(b.String(), out)
				b.Reset()
			}
			if b.Len() == 0 && r != '▁' {
				b.WriteRune('▁')
			}
			b.WriteRune(r)
		}
	}
	if b.Len() > 0 {
		out = t.segment(b.String(), out)
	}
	return out
}
