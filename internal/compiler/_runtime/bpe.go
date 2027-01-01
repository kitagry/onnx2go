package main

import (
	"context"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"unicode/utf8"

	"github.com/gomlx/go-huggingface/tokenizers/api"
	"github.com/gomlx/go-huggingface/tokenizers/hftokenizer"
)

const startID, endID, padID = 50281, 50282, 50283
const tokenizerHash = "9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1"

type Tokenizer struct{ bpe *hftokenizer.Tokenizer }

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
	return &Tokenizer{tok}, nil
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
		rows[i] = t.bpe.Encode(tokenizerNFC(s))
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
