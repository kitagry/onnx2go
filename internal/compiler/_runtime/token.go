package main

import (
	"crypto/sha256"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"math"
	"os"
	"strings"
	"unicode/utf8"
)

type piece struct {
	id    int64
	score float64
}
type Tokenizer struct {
	vocab   map[string]piece
	special [256][]string
	limit   int
	penalty float64
	chars   []byte
}

func TokenizerFrom(path string) (*Tokenizer, error) {
	data, e := os.ReadFile(path)
	if e != nil {
		return nil, e
	}
	if fmt.Sprintf("%x", sha256.Sum256(data)) != tokenizerHash {
		return nil, errors.New("unsupported tokenizer")
	}
	var cfg struct {
		Normalizer struct {
			Table       []byte `json:"precompiled_charsmap"`
			Normalizers []struct {
				Table []byte `json:"precompiled_charsmap"`
			} `json:"normalizers"`
		} `json:"normalizer"`
		Model struct {
			Vocab [][2]jsontext.Value `json:"vocab"`
		} `json:"model"`
		Added []struct {
			Content string `json:"content"`
		} `json:"added_tokens"`
	}
	if e = json.Unmarshal(data, &cfg); e != nil {
		return nil, e
	}
	if len(cfg.Model.Vocab) != vocabSize {
		return nil, errors.New("wrong vocabulary")
	}
	t := &Tokenizer{chars: cfg.Normalizer.Table, vocab: make(map[string]piece, vocabSize)}
	if len(cfg.Normalizer.Normalizers) > 0 {
		t.chars = cfg.Normalizer.Normalizers[0].Table
	}
	for i, a := range cfg.Model.Vocab {
		var key string
		var score float64
		if json.Unmarshal(a[0], &key) != nil || json.Unmarshal(a[1], &score) != nil || key == "" {
			return nil, errors.New("bad token")
		}
		t.vocab[key] = piece{int64(i), score}
		t.penalty = min(t.penalty, score-10)
		t.limit = max(t.limit, len(key))
	}
	for _, a := range cfg.Added {
		if a.Content == "" {
			return nil, errors.New("empty special")
		}
		first := a.Content[0]
		t.special[first] = append(t.special[first], a.Content)
	}
	return t, nil
}
func (t *Tokenizer) encode(s string) []int64 {
	var out []int64
	start := 0
	for i := 0; i < len(s); i++ {
		for _, k := range t.special[s[i]] {
			if !strings.HasPrefix(s[i:], k) {
				continue
			}
			if start < i {
				out = t.text(s[start:i], out)
			}
			out = append(out, t.vocab[k].id)
			start = i + len(k)
			i = start - 1
			break
		}
	}
	if start < len(s) {
		out = t.text(s[start:], out)
	}
	return out
}
func (t *Tokenizer) segment(s string, out []int64) []int64 {
	type state struct {
		piece
		prev int
	}
	dp := make([]state, len(s)+1)
	for j := 1; j <= len(s); j++ {
		dp[j].score = math.Inf(-1)
	}
	for i := range s {
		_, size := utf8.DecodeRuneInString(s[i:])
		for j := i + size; j <= min(len(s), i+t.limit); j++ {
			p, ok := t.vocab[s[i:j]]
			if !ok {
				if j != i+size {
					continue
				}
				p = piece{-1, t.penalty}
			}
			p.score += dp[i].score
			if p.score > dp[j].score {
				dp[j] = state{p, i}
			}
		}
	}
	start := len(out)
	for i := len(s); i > 0; i = dp[i].prev {
		if dp[i].id < 0 {
			if len(t.chars) > 0 {
				if len(out) == start || out[len(out)-1] != 3 {
					out = append(out, 3)
				}
			} else {
				for j := i - 1; j >= dp[i].prev; j-- {
					out = append(out, 15+int64(s[j]))
				}
			}
		} else {
			out = append(out, dp[i].id)
		}
	}
	for i, j := start, len(out)-1; i < j; i, j = i+1, j-1 {
		out[i], out[j] = out[j], out[i]
	}
	return out
}
