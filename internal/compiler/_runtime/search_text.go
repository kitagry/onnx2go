//go:build (e5 || minilm) && goexperiment.simd && amd64.v3

package main

import (
	"context"
	"errors"
	"math"
)

type Response struct {
	Order      []int
	Scores     []float32
	Embeddings [][]float32
}

func meanPool(x []float32, spans []int, mask []int64, n int) ([]float32, error) {
	out := make([]float32, len(spans)*width)
	for i, size := range spans {
		v := out[i*width : (i+1)*width]
		valid := 0
		for _, keep := range mask[i*n : i*n+size] {
			row := x[:width]
			x = x[width:]
			if keep == 0 {
				continue
			}
			valid++
			for j, a := range row {
				v[j] += a
			}
		}
		if valid == 0 {
			return nil, errors.New("empty attention mask")
		}
		for j := range v {
			v[j] /= float32(valid)
			if !finite(v[j]) {
				return nil, errors.New("nonfinite mean")
			}
		}
	}
	return out, nil
}
func unit(out []float32, err error) ([]float32, error) {
	if err != nil {
		return nil, err
	}
	for i := 0; i < len(out); i += width {
		v := out[i : i+width]
		var sum float64
		for j := range v {
			sum += float64(v[j]) * float64(v[j])
		}
		norm := float32(math.Sqrt(sum))
		if !finite(norm) || norm == 0 {
			return nil, errors.New("invalid embedding norm")
		}
		for j := range v {
			v[j] /= norm
		}
	}
	return out, nil
}

func finish(v []float32) Response {
	rows := make([][]float32, len(v)/width)
	scores := make([]float32, len(rows)-1)
	for i := range rows {
		rows[i] = v[i*width : (i+1)*width]
		if i > 0 {
			var dot float64
			for j, x := range rows[i] {
				dot += float64(x) * float64(rows[0][j])
			}
			scores[i-1] = float32(dot)
		}
	}
	return Response{Rank(scores), scores, rows}
}

func (t *Tokenizer) batch(ctx context.Context, q Request) ([]int64, []int64, int) {
	rows := make([][]int64, len(q.Docs)+1)
	n := 0
	for i := range rows {
		if ctx.Err() != nil {
			return nil, nil, 0
		}
		var text string
		if i == 0 {
			text = queryPrefix + q.Query
		} else {
			text = docPrefix + q.Docs[i-1]
		}
		ids := t.encode(text)
		ids = ids[:min(len(ids), maxLength-2)]
		rows[i] = append(append([]int64{startID}, ids...), endID)
		n = max(n, len(rows[i]))
	}
	return padded(rows, n, padID)
}
