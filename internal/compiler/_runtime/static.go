package main

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json/v2"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"strings"

	"github.com/gomlx/go-huggingface/tokenizers/api"
	"github.com/gomlx/go-huggingface/tokenizers/hftokenizer"
)

const tokenizerHash = "833add01c9eb44e78ffb2d9195caace320de0fcf64d1f4d95bc541b6e30a9fc9"
const width, vocabulary, maxBatch = 1024, 32768, 11

type Tokenizer struct{ tokenizer *hftokenizer.Tokenizer }

func TokenizerFrom(path string) (*Tokenizer, error) {
	data, err := tokenizerData(path)
	if err != nil {
		return nil, err
	}
	var cfg hftokenizer.TokenizerJSON
	if err = json.Unmarshal(data, &cfg); err != nil {
		return nil, err
	}
	cfg.Normalizer.Normalizers = []hftokenizer.Normalizer{
		{Type: "Replace", Pattern: &hftokenizer.Pattern{Regex: "[\x01-\x08\x0b\x0e-\x1f\x7f\u008f\u009f]"}},
		{Type: "Replace", Pattern: &hftokenizer.Pattern{Regex: "[\t\n\f\r\u1680\u200b-\u200f\u2028\u2029\u2581\ufeff\ufffd]"}, Content: " "},
		{Type: "NFKC"},
		{Type: "Replace", Pattern: &hftokenizer.Pattern{String: "İ"}, Content: "i\u0307"},
		{Type: "Lowercase"},
	}
	t, err := hftokenizer.NewFromStruct(&api.Config{}, &cfg)
	if err != nil {
		return nil, err
	}
	if err = t.With(api.EncodeOptions{}); err != nil {
		return nil, err
	}
	return &Tokenizer{t}, nil
}

// The pinned NFKC tables leave these out-of-vocabulary characters intact, unlike newer Unicode versions.
func staticRune(r rune) rune {
	switch {
	case r == 0x32ff, 0xa7f1 <= r && r <= 0xa7f4, r == 0xab69,
		0x10781 <= r && r <= 0x10785, 0x10787 <= r && r <= 0x107b0,
		0x107b2 <= r && r <= 0x107ba, 0x1ccd6 <= r && r <= 0x1ccf9,
		0x1e030 <= r && r <= 0x1e06d, r == 0x1f16c, 0x1fbf0 <= r && r <= 0x1fbf9:
		return '\ue000'
	}
	return r
}

func (t *Tokenizer) Encode(text string) []int {
	return t.tokenizer.Encode(strings.Map(staticRune, text))
}

type Tensor[T int64 | float32] struct {
	Shape []int
	Data  []T
}
type Input struct{ InputIds, AttentionMask Tensor[int64] }
type Output struct{ SentenceEmbedding Tensor[float32] }
type Model struct{ weights []float32 }

func Load(path string) (*Model, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(data) != vocabulary*width*4 || fmt.Sprintf("%x", sha256.Sum256(data)) != checksum {
		return nil, errors.New("weight checksum")
	}
	w := make([]float32, vocabulary*width)
	for i := range w {
		w[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
	}
	return &Model{w}, nil
}

func (m *Model) Run(ctx context.Context, in Input) (Output, error) {
	if err := ctx.Err(); err != nil {
		return Output{}, err
	}
	shape := in.InputIds.Shape
	if len(shape) != 2 || shape[0] < 1 || shape[0] > maxBatch || shape[1] < 0 || shape[1] > math.MaxInt/shape[0] || !slices.Equal(shape, in.AttentionMask.Shape) || len(in.InputIds.Data) != shape[0]*shape[1] || len(in.AttentionMask.Data) != len(in.InputIds.Data) {
		return Output{}, errors.New("invalid static embedding input")
	}
	data := make([]float32, shape[0]*width)
	for row := range shape[0] {
		dst := data[row*width : (row+1)*width]
		count := 0
		for j := range shape[1] {
			idx := row*shape[1] + j
			id, mask := in.InputIds.Data[idx], in.AttentionMask.Data[idx]
			if id < 0 || id >= vocabulary || mask < 0 || mask > 1 {
				return Output{}, errors.New("invalid token or mask")
			}
			if mask == 0 {
				continue
			}
			if err := ctx.Err(); err != nil {
				return Output{}, err
			}
			count++
			for k, v := range m.weights[id*width : (id+1)*width] {
				dst[k] += v
			}
		}
		if count > 0 {
			for k := range dst {
				dst[k] /= float32(count)
			}
		}
	}
	return Output{Tensor[float32]{[]int{shape[0], width}, data}}, ctx.Err()
}

func (t *Tokenizer) Batch(texts []string) (Input, error) {
	if len(texts) == 0 || len(texts) > maxBatch {
		return Input{}, errors.New("expected 1 to 11 texts")
	}
	rows := make([][]int64, len(texts))
	n := 0
	for i, text := range texts {
		ids := t.Encode(text)
		rows[i] = make([]int64, len(ids))
		for j, id := range ids {
			rows[i][j] = int64(id)
		}
		n = max(n, len(ids))
	}
	ids, mask, _ := padded(rows, n, 1)
	return Input{Tensor[int64]{[]int{len(rows), n}, ids}, Tensor[int64]{[]int{len(rows), n}, mask}}, nil
}

type Response struct {
	Order      []int
	Scores     []float32
	Embeddings [][]float32
}

func (m *Model) Search(ctx context.Context, tok *Tokenizer, q Request) (Response, error) {
	if err := ctx.Err(); err != nil {
		return Response{}, err
	}
	if len(q.Docs) == 0 || len(q.Docs) >= maxBatch {
		return Response{}, errors.New("expected 1 to 10 documents")
	}
	in, err := tok.Batch(append([]string{q.Query}, q.Docs...))
	if err != nil {
		return Response{}, err
	}
	out, err := m.Run(ctx, in)
	if err != nil {
		return Response{}, err
	}
	scores := make([]float32, len(q.Docs))
	embeddings := make([][]float32, len(q.Docs)+1)
	for i := range embeddings {
		row := out.SentenceEmbedding.Data[i*width : (i+1)*width : (i+1)*width]
		embeddings[i] = row
		var norm float64
		for _, x := range row {
			norm += float64(x) * float64(x)
		}
		if norm == 0 {
			continue
		}
		scale := float32(1 / math.Sqrt(norm))
		var score float64
		for j := range row {
			row[j] *= scale
			if i > 0 {
				score += float64(row[j]) * float64(embeddings[0][j])
			}
		}
		if i > 0 {
			scores[i-1] = float32(score)
		}
	}
	return Response{Order: Rank(scores), Scores: scores, Embeddings: embeddings}, nil
}
