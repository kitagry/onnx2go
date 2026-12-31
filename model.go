//go:build goexperiment.simd && amd64.v3

package main

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"unsafe"
)

type layer struct {
	pre, q, p, scale, a, b, freq []float32
	local                        bool
}
type Model struct {
	embed, start, end, head, hn, class, bias []float32
	layers                                   [10]layer
}
type Scratch struct{ buf []float32 }

func Load(path string) (*Model, error) {
	f, e := os.Open(path)
	if e != nil {
		return nil, e
	}
	defer f.Close()
	st, e := f.Stat()
	if e != nil {
		return nil, e
	}
	if st.Size() != 4*count {
		return nil, errors.New("weight length")
	}
	w := make([]float32, count)
	raw := unsafe.Slice((*byte)(unsafe.Pointer(&w[0])), 4*count)
	if _, e = io.ReadFull(f, raw); e != nil {
		return nil, e
	}
	if fmt.Sprintf("%x", sha256.Sum256(raw)) != checksum {
		return nil, errors.New("weight checksum")
	}
	return bind(w), nil
}
func (l layer) apply(ctx context.Context, mask []int64, n int, spans []int, last bool, x, z, y, q, g []float32) error {

	if e := ctx.Err(); e != nil {
		return e
	}
	in := x
	if l.pre != nil {
		norm(x, l.pre, z)
		in = z
	}
	qkv(in, l.q, nil, q)
	pos := 0
	for b, size := range spans {
		if e := ctx.Err(); e != nil {
			return e
		}
		dst := pos
		if last {
			dst = b
			copy(x[b*256:], x[pos*256:(pos+1)*256])
		}
		l.attention(q[pos*768:], z[dst*256:], mask[b*n:b*n+size], last)
		pos += size
	}
	if last {
		r := (len(spans) + 3) / 4 * 4 * 256
		x, z, y, q, g = x[:r], z[:r], y[:r], q[:8*r], g[:4*r]
	}
	proj(z, l.p, x, y)
	norm(y, l.scale, z)
	if err := ctx.Err(); err != nil {
		return err
	}
	wi(z, l.a, nil, q)
	activate(q, g, true)
	wo(g, l.b, y, x)
	return nil
}
func Probability(v float32) float64 { return 1 / (1 + math.Exp(-float64(v))) }

func layout(mask []int64, n int) ([]int, int) {
	spans := make([]int, len(mask)/n)
	total := 0
	for b := range spans {
		size := n
		if mask[b*n] == 1 {
			for size > 1 && mask[b*n+size-1] == 0 {
				size--
			}
		}
		spans[b] = size
		total += size
	}
	return spans, total
}
