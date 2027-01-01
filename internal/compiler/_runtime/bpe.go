package main

import (
	"context"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/gomlx/go-huggingface/tokenizers/api"
	"github.com/gomlx/go-huggingface/tokenizers/hftokenizer"
)

const startID, endID, padID = 50281, 50282, 50283
const tokenizerHash = "9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1"

type rawToken struct {
	ID         int    `json:"id"`
	Content    string `json:"content"`
	LeftStrip  bool   `json:"lstrip"`
	Normalized bool   `json:"normalized"`
}
type Tokenizer struct {
	bpe *hftokenizer.Tokenizer
	raw []rawToken
}

func TokenizerFrom(path string) (*Tokenizer, error) {
	data, err := tokenizerData(path)
	if err != nil {
		return nil, err
	}
	var cfg map[string]jsontext.Value
	if err = json.Unmarshal(data, &cfg); err != nil {
		return nil, err
	}
	delete(cfg, "normalizer")
	var added []jsontext.Value
	if err = json.Unmarshal(cfg["added_tokens"], &added); err != nil {
		return nil, err
	}
	var raw []rawToken
	normalized := added[:0]
	for _, value := range added {
		var token rawToken
		if err = json.Unmarshal(value, &token); err != nil {
			return nil, err
		}
		if token.Normalized {
			normalized = append(normalized, value)
		} else {
			raw = append(raw, token)
		}
	}
	cfg["added_tokens"], err = json.Marshal(normalized)
	if err != nil {
		return nil, err
	}
	data, err = json.Marshal(cfg)
	if err != nil {
		return nil, err
	}
	tok, err := hftokenizer.NewFromContent(&api.Config{}, data)
	if err != nil {
		return nil, err
	}
	if err = tok.With(api.EncodeOptions{}); err != nil {
		return nil, err
	}
	return &Tokenizer{tok, raw}, nil
}

func (t *Tokenizer) encode(s string) []int {
	var ids []int
	start := 0
	for i := 0; i < len(s); {
		j := strings.IndexAny(s[i:], "[<")
		if j < 0 {
			break
		}
		pos := i + j
		i = pos + 1
		for _, token := range t.raw {
			if !strings.HasPrefix(s[pos:], token.Content) {
				continue
			}
			prefix := s[start:pos]
			if token.LeftStrip {
				prefix = strings.TrimRightFunc(prefix, unicode.IsSpace)
			}
			if prefix != "" {
				ids = append(ids, t.bpe.Encode(tokenizerNFC(prefix))...)
			}
			ids = append(ids, token.ID)
			start = pos + len(token.Content)
			i = start
			break
		}
	}
	if start == 0 {
		return t.bpe.Encode(tokenizerNFC(s))
	}
	if start < len(s) {
		ids = append(ids, t.bpe.Encode(tokenizerNFC(s[start:]))...)
	}
	return ids
}

func (t *Tokenizer) Tokenize(ctx context.Context, texts []string) (Input, error) {
	if len(texts) == 0 || len(texts) > maxBatch {
		return Input{}, errors.New("invalid batch size")
	}
	rows := make([][]int, len(texts))
	n := 0
	for i, s := range texts {
		if err := ctx.Err(); err != nil {
			return Input{}, err
		}
		if !utf8.ValidString(s) {
			return Input{}, errors.New("invalid UTF-8")
		}
		rows[i] = t.encode(s)
		n = max(n, len(rows[i])+2)
		if n > maxLength {
			return Input{}, errors.New("sequence too long")
		}
	}
	shape := []int{len(rows), n}
	ids := make([]int64, len(rows)*n)
	mask := make([]int64, len(ids))
	for i, row := range rows {
		dst := ids[i*n : (i+1)*n]
		dst[0] = startID
		for j, id := range row {
			dst[j+1] = int64(id)
		}
		dst[len(row)+1] = endID
		for j := range dst {
			if j < len(row)+2 {
				mask[i*n+j] = 1
			} else {
				dst[j] = padID
			}
		}
	}
	return Input{InputIds: Tensor[int64]{shape, ids}, AttentionMask: Tensor[int64]{shape, mask}}, ctx.Err()
}
