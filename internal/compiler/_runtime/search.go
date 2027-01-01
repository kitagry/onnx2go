//go:build (e5 || minilm) && goexperiment.simd && amd64.v3

package main

import (
	"context"
	"errors"
	"math"
)

const maxBatch, expansion = 11, 4

type Model struct {
	embed, types, positions, start, bias []float32
	layers                               []layer
}
type layer struct {
	q, p, a, b, qBias, pBias, aBias, bBias []float32
	pre, preBias, scale, scaleBias         []float32
}
type Response struct {
	Order      []int
	Scores     []float32
	Embeddings [][]float32
}

func (m *Model) lookup(dst []float32, id, pos, typ int) {
	word := m.embed[id*width : (id+1)*width]
	position := m.positions[pos*width : (pos+1)*width]
	for i, x := range word {
		dst[i] = x + m.types[typ*width+i] + position[i]
	}
}
func (m *Model) normalize(x []float32) { normalize(x, m.start, m.bias, x) }

func addBias(dst, bias, skip []float32) {
	for i := 0; i < len(dst); i += len(bias) {
		for j := 0; j < len(bias); j += lanes {
			v := loadVec(dst[i+j:]).Add(loadVec(bias[j:]))
			if skip != nil {
				v = v.Add(loadVec(skip[i+j:]))
			}
			v.Store(dst[i+j:])
		}
	}
}
func (l *layer) apply(ctx context.Context, workers int, mask []int64, n int, spans []int, _ bool, x, z, y, q []float32) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if workers == 1 && exactRows() {
		size := 0
		for _, span := range spans {
			size += span * width
		}
		x, z, y, q = x[:size], z[:size], y[:size], q[:expansion*size]
	}
	l.projectRows(workers, x, z, q)
	offset := 0
	for i, size := range spans {
		if err := ctx.Err(); err != nil {
			return err
		}
		attention(workers, q[3*offset:], z[offset:], mask[i*n:i*n+size], false, false, !miniLM)
		offset += size * width
	}

	l.feedRows(ctx, workers, x, z, y, q)
	return ctx.Err()
}
func (l layer) project(x, _, q []float32) {
	qkv(x, l.q, nil, q)
	addBias(q[:3*len(x)], l.qBias, nil)
	if miniLM {
		scale := 1 / float32(math.Sqrt(headWidth))
		factor := splat(float32(math.Sqrt(float64(scale))))
		for i := 0; i < 3*len(x); i += 3 * width {
			for j := i; j < i+2*width; j += lanes {
				loadVec(q[j:]).Mul(factor).Store(q[j:])
			}
		}
	}
}
func (l layer) feedForward(ctx context.Context, x, z, y, q []float32) {
	proj(z, l.p, nil, y)
	addBias(y, l.pBias, x)
	normalize(y, l.pre, l.preBias, y)
	if ctx.Err() != nil {
		return
	}
	wi(y, l.a, nil, q)
	addBias(q, l.aBias, nil)
	activation(q)
	wo(q, l.b, nil, x)
	addBias(x, l.bBias, y)
	normalize(x, l.scale, l.scaleBias, x)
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
