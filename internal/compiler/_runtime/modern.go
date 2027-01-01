package main

import (
	"context"
	"errors"
	"math"
)

const maxLength, maxBatch, expansion = 8192, 10, 3

type layer struct {
	pre, q, p, scale, a, b, freq []float32
	local                        bool
}
type Model struct {
	embed, start, end, head, hn, bias []float32
	layers                            []layer
}

func (m *Model) lookup(dst []float32, id, _, _ int) {
	panel := m.embed[id/16*16*width:]
	for i := range dst {
		dst[i] = panel[i*16+id%16]
	}
}
func scaleScore(v vector) vector { return v.Mul(splat(.124999993)) }
func sum8(a [8]float32) float32 {
	return ((a[0] + a[4]) + (a[2] + a[6])) + ((a[1] + a[5]) + (a[3] + a[7]))
}
func normalize(x, scale, _, y []float32) {
	for i := 0; i < len(x); i += width {
		var sums, squares [8]float32
		row := x[i : i+width]
		for j, v := range row {
			sums[j%8] += v
		}
		mean := sum8(sums) / width
		for j, v := range row {
			d := float64(v - mean)
			squares[j%8] = float32(math.FMA(d, d, float64(squares[j%8])))
		}
		inv := 1 / float32(math.Sqrt(float64(sum8(squares)/width+epsilon)))
		for j, v := range row {
			y[i+j] = (v - mean) * inv * scale[j]
		}
	}
}
func (m *Model) normalize(x []float32) { norm(x, m.start, x) }
func (l *layer) project(x, z, q []float32) {
	if l.pre != nil {
		norm(x, l.pre, z)
		x = z
	}
	qkv(x, l.q, nil, q)
}
func (l *layer) feedForward(ctx context.Context, x, z, y, q []float32) {
	proj(z, l.p, x, y)
	norm(y, l.scale, z)
	if ctx.Err() != nil {
		return
	}
	wi(z, l.a, nil, q)
	const half = expansion * width / 2
	for i := 0; i < len(q); i += 2 * half {
		activation(q[i : i+half])
		for j, v := range q[i : i+half] {
			q[i/2+j] = v * q[i+half+j]
		}
	}
	wo(q[:len(q)/2], l.b, y, x)
}
func (l *layer) apply(ctx context.Context, workers int, mask []int64, n int, spans []int, last bool, x, z, y, q []float32) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	l.projectRows(workers, x, z, q)
	for j := range n {
		for d, f := range l.freq {
			s, c := rotaryAngles(float32(j) * f)
			for b := range spans {
				offset := (b*n + j) * 3 * width
				for h := 0; h < 2*width; h += headWidth {
					i := offset + h + d
					a, v := q[i], q[i+32]
					q[i] = float32(a*c) - float32(v*s)
					q[i+32] = float32(v*c) + float32(a*s)
				}
			}
		}
	}
	for b := range spans {
		if err := ctx.Err(); err != nil {
			return err
		}
		attention(workers, q[b*n*3*width:], z[b*n*width:], mask[b*n:(b+1)*n], false, l.local, true)
	}
	l.feedRows(ctx, workers, x, z, y, q)
	return ctx.Err()
}
func (m *Model) logits(ctx context.Context, x, z, y []float32, total int) ([]float32, error) {
	norm(x, m.end, z)
	dense(z, m.head, nil, y)
	activation(y)
	norm(y, m.hn, z)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	out := make([]float32, len(x)/width*vocabulary)
	for i := 0; i < total; i += 32 {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		end := min(i+32, len(x)/width)
		decoder(z[i*width:end*width], m.embed, nil, out[i*vocabulary:end*vocabulary])
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for rowIndex := i; rowIndex < min(end, total); rowIndex++ {
			row := out[rowIndex*vocabulary : (rowIndex+1)*vocabulary]
			for j, b := range m.bias {
				row[j] += b
				if !finite(row[j]) {
					return nil, errors.New("nonfinite output")
				}
			}
		}
	}
	return out[:total*vocabulary], ctx.Err()
}
