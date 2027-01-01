//go:build (e5 || minilm) && goexperiment.simd && amd64.v3

package main

import (
	"context"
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
