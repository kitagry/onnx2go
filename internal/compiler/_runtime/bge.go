//go:build bge

package main

import (
	"context"
	"encoding/json/v2"
	"errors"
	"math"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/gomlx/go-huggingface/tokenizers/api"
	"github.com/gomlx/go-huggingface/tokenizers/hftokenizer"
	unorm "golang.org/x/text/unicode/norm"
)

const miniLM = false
const maxLength = 512
const queryPrefix, docPrefix = "Represent this sentence for searching relevant passages: ", ""
const startID, endID, padID, unknownID = 101, 102, 0, 100
const tokenizerHash = "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"

type Tokenizer struct {
	tokenizer, multibyte *hftokenizer.Tokenizer
	wordLimit            int
}

func TokenizerFrom(path string) (*Tokenizer, error) {
	data, err := tokenizerData(path)
	if err != nil {
		return nil, err
	}
	var cfg hftokenizer.TokenizerJSON
	if err = json.Unmarshal(data, &cfg); err != nil {
		return nil, err
	}
	t, err := hftokenizer.NewFromStruct(&api.Config{}, &cfg)
	if err != nil {
		return nil, err
	}
	if err = t.With(api.EncodeOptions{IncludeSpans: true}); err != nil {
		return nil, err
	}
	wide := cfg
	wide.Model.MaxInputCharsPerWord *= utf8.UTFMax
	retry, err := hftokenizer.NewFromStruct(&api.Config{}, &wide)
	if err != nil {
		return nil, err
	}
	if err = retry.With(api.EncodeOptions{}); err != nil {
		return nil, err
	}
	return &Tokenizer{t, retry, cfg.Model.MaxInputCharsPerWord}, nil
}

func (t *Tokenizer) encode(text string) []int64 {
	text = strings.ToValidUTF8(text, "\uFFFD")
	for _, lead := range [...]byte{0xD8, 0xDF, 0xE0, 0xE1, 0xE2, 0xEA, 0xEF, 0xF0} {
		if strings.IndexByte(text, lead) >= 0 {
			text = strings.Map(wordPieceRune, text)
			break
		}
	}
	encoded := t.tokenizer.EncodeWithAnnotations(text)
	ids := make([]int64, 0, min(len(encoded.IDs), maxLength-2))
	for i, id := range encoded.IDs {
		if len(ids) >= maxLength-2 {
			break
		}
		// GoMLX counts bytes, so retry rejected words within the normalized character limit.
		if id == unknownID {
			span := encoded.Spans[i]
			word := text[span.Start:span.End]
			normalized := t.tokenizer.Normalize(word)
			if len(normalized) > t.wordLimit && utf8.RuneCountInString(normalized) <= t.wordLimit {
				for _, piece := range t.multibyte.Encode(word) {
					ids = append(ids, int64(piece))
				}
				continue
			}
		}
		ids = append(ids, int64(id))
	}
	return ids
}

func (t *Tokenizer) Tokenize(ctx context.Context, q Request) (Input, error) {
	if len(q.Docs) >= maxBatch {
		return Input{}, errors.New("expected at most 10 documents")
	}
	ids, mask, n := t.batch(ctx, q)
	if err := ctx.Err(); err != nil {
		return Input{}, err
	}
	shape := []int{len(q.Docs) + 1, n}
	return Input{Tensor[int64]{shape, ids}, Tensor[int64]{shape, mask}, Tensor[int64]{shape, make([]int64, len(ids))}}, nil
}

func clsPool(x []float32, spans []int, mask []int64, n int) ([]float32, error) {
	out := make([]float32, len(spans)*width)
	for i, size := range spans {
		if mask[i*n] != 1 {
			return nil, errors.New("masked CLS token")
		}
		copy(out[i*width:], x[:width])
		x = x[size*width:]
	}
	return out, nil
}

func scaleScore(v vector) vector { return v.Mul(splat(1 / float32(math.Sqrt(headWidth)))) }

func normalize(x, scale, bias, y []float32) {
	for i := 0; i < len(x); i += width {
		row := x[i : i+width]
		var sum float64
		for _, v := range row {
			sum += float64(v)
		}
		avg := float32(sum / width)
		mean := splat(avg)
		var partial [8]float32
		if lanes == 8 {
			var sq vector
			for j := 0; j < width; j += lanes {
				d := loadVec(row[j:]).Sub(mean)
				sq = d.MulAdd(d, sq)
			}
			sq.Store(partial[:])
		} else {
			for j, v := range row {
				d := float64(v - avg)
				partial[j%8] = float32(math.FMA(d, d, float64(partial[j%8])))
			}
		}
		for k := 4; k > 0; k /= 2 {
			for j := range k {
				partial[j] += partial[j+k]
			}
		}
		inv := splat(1 / float32(math.Sqrt(float64(partial[0]/width+epsilon))))
		for j := 0; j < width; j += lanes {
			loadVec(row[j:]).Sub(mean).Mul(inv).MulAdd(loadVec(scale[j:]), loadVec(bias[j:])).Store(y[i+j:])
		}
	}
}

// These out-of-vocabulary runes preserve the pinned tokenizer's word boundaries and normalized lengths.
func wordPieceRune(r rune) rune {
	switch {
	case 0xF900 <= r && r <= 0xFAFF || 0x2F800 <= r && r <= 0x2FA1F:
		r, _ = utf8.DecodeRuneInString(unorm.NFD.String(string(r)))
	case unicode.Is(unknownWordRunes, r):
		return '\u0378'
	case r == 0x166D || r == 0x111C9:
		return '\u203D'
	case r == 0x1734 || r == 0x1171E:
		return '\u0300'
	}
	return r
}

var unknownWordRunes = &unicode.RangeTable{
	R16: []unicode.Range16{
		{0x61D, 0x61D, 1}, {0x7FD, 0x7FD, 1}, {0x890, 0x891, 1},
		{0x897, 0x89F, 1}, {0x8CA, 0x8E2, 1}, {0x9FD, 0x9FE, 1},
		{0xA76, 0xA76, 1}, {0xAFA, 0xAFF, 1}, {0xB55, 0xB55, 1},
		{0xC04, 0xC04, 1}, {0xC3C, 0xC3C, 1}, {0xC77, 0xC77, 1},
		{0xC84, 0xC84, 1}, {0xD00, 0xD00, 1}, {0xD3B, 0xD3C, 1},
		{0xD81, 0xD81, 1}, {0xEBA, 0xEBA, 1}, {0xECE, 0xECE, 1},
		{0x180F, 0x180F, 1}, {0x1885, 0x1886, 1}, {0x1ABF, 0x1ADD, 1},
		{0x1AE0, 0x1AEB, 1}, {0x1B4E, 0x1B4F, 1}, {0x1B7D, 0x1B7F, 1},
		{0x1DF6, 0x1DFB, 1}, {0x2E43, 0x2E4F, 1}, {0x2E52, 0x2E5D, 1},
		{0xA82C, 0xA82C, 1}, {0xA8C5, 0xA8C5, 1}, {0xA8FF, 0xA8FF, 1},
		{0xA9BD, 0xA9BD, 1},
	},
	R32: []unicode.Range32{
		{0x10D24, 0x10D27, 1}, {0x10D69, 0x10D6E, 1}, {0x10EAB, 0x10EAD, 1},
		{0x10ED0, 0x10ED0, 1}, {0x10EFA, 0x10EFF, 1}, {0x10F46, 0x10F50, 1},
		{0x10F55, 0x10F59, 1}, {0x10F82, 0x10F89, 1}, {0x11070, 0x11070, 1},
		{0x11073, 0x11074, 1}, {0x110C2, 0x110C2, 1}, {0x110CD, 0x110CD, 1},
		{0x111CF, 0x111CF, 1}, {0x1123E, 0x1123E, 1}, {0x11241, 0x11241, 1},
		{0x1133B, 0x1133B, 1}, {0x113BB, 0x113C0, 1}, {0x113CE, 0x113CE, 1},
		{0x113D0, 0x113D0, 1}, {0x113D2, 0x113D2, 1}, {0x113D4, 0x113D5, 1},
		{0x113D7, 0x113D8, 1}, {0x113E1, 0x113E2, 1}, {0x11438, 0x1143F, 1},
		{0x11442, 0x11444, 1}, {0x11446, 0x11446, 1}, {0x1144B, 0x1144F, 1},
		{0x1145A, 0x1145B, 1}, {0x1145D, 0x1145E, 1}, {0x11660, 0x1166C, 1},
		{0x116B9, 0x116B9, 1}, {0x1182F, 0x11837, 1}, {0x11839, 0x1183B, 1},
		{0x1193B, 0x1193C, 1}, {0x1193E, 0x1193E, 1}, {0x11943, 0x11946, 1},
		{0x119D4, 0x119D7, 1}, {0x119DA, 0x119DB, 1}, {0x119E0, 0x119E0, 1},
		{0x119E2, 0x119E2, 1}, {0x11A01, 0x11A0A, 1}, {0x11A33, 0x11A38, 1},
		{0x11A3B, 0x11A47, 1}, {0x11A51, 0x11A56, 1}, {0x11A59, 0x11A5B, 1},
		{0x11A8A, 0x11A96, 1}, {0x11A98, 0x11A9C, 1}, {0x11A9E, 0x11AA2, 1},
		{0x11B00, 0x11B09, 1}, {0x11B60, 0x11B60, 1}, {0x11B62, 0x11B64, 1},
		{0x11B66, 0x11B66, 1}, {0x11BE1, 0x11BE1, 1}, {0x11C30, 0x11C36, 1},
		{0x11C38, 0x11C3D, 1}, {0x11C3F, 0x11C3F, 1}, {0x11C41, 0x11C45, 1},
		{0x11C70, 0x11C71, 1}, {0x11C92, 0x11CA7, 1}, {0x11CAA, 0x11CB0, 1},
		{0x11CB2, 0x11CB3, 1}, {0x11CB5, 0x11CB6, 1}, {0x11D31, 0x11D36, 1},
		{0x11D3A, 0x11D3A, 1}, {0x11D3C, 0x11D3D, 1}, {0x11D3F, 0x11D45, 1},
		{0x11D47, 0x11D47, 1}, {0x11D90, 0x11D91, 1}, {0x11D95, 0x11D95, 1},
		{0x11D97, 0x11D97, 1}, {0x11EF3, 0x11EF4, 1}, {0x11EF7, 0x11EF8, 1},
		{0x11F00, 0x11F01, 1}, {0x11F36, 0x11F3A, 1}, {0x11F40, 0x11F40, 1},
		{0x11F42, 0x11F4F, 1}, {0x11F5A, 0x11F5A, 1}, {0x11FFF, 0x11FFF, 1},
		{0x12FF1, 0x12FF2, 1}, {0x13430, 0x13440, 1}, {0x13447, 0x13455, 1},
		{0x1611E, 0x16129, 1}, {0x1612D, 0x1612F, 1}, {0x16D6D, 0x16D6F, 1},
		{0x16E97, 0x16E9A, 1}, {0x16F4F, 0x16F4F, 1}, {0x16FE2, 0x16FE2, 1},
		{0x16FE4, 0x16FE4, 1}, {0x1CF00, 0x1CF2D, 1}, {0x1CF30, 0x1CF46, 1},
		{0x1E000, 0x1E006, 1}, {0x1E008, 0x1E018, 1}, {0x1E01B, 0x1E021, 1},
		{0x1E023, 0x1E024, 1}, {0x1E026, 0x1E02A, 1}, {0x1E08F, 0x1E08F, 1},
		{0x1E130, 0x1E136, 1}, {0x1E2AE, 0x1E2AE, 1}, {0x1E2EC, 0x1E2EF, 1},
		{0x1E4EC, 0x1E4EF, 1}, {0x1E5EE, 0x1E5EF, 1}, {0x1E5FF, 0x1E5FF, 1},
		{0x1E6E3, 0x1E6E3, 1}, {0x1E6E6, 0x1E6E6, 1}, {0x1E6EE, 0x1E6EF, 1},
		{0x1E6F5, 0x1E6F5, 1}, {0x1E944, 0x1E94A, 1}, {0x1E95E, 0x1E95F, 1},
		{0x2B820, 0x2B91F, 1},
	},
}
