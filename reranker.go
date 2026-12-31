//go:build goexperiment.simd && amd64.v3 && !e5

package main

import (
	"context"
	"math"
	"strings"
	"time"
)

type layer struct {
	pre, q, p, scale, a, b, freq []float32
	local                        bool
}
type Model struct {
	embed, start, end, head, hn, class, bias []float32
	layers                                   []layer
}

const maxLength, maxBatch, expansion, extra = 256, 10, 8, 4
const tokenizerHash = "0a94ac9a0a02c067bdef25b72ae9f4ee33f48f552e55988d444f6d25eeb1d062"
const vocabSize = 102400

func (m *Model) lookup(dst []float32, id, pos int) { copy(dst, m.embed[id*width:(id+1)*width]) }
func (m *Model) normalize(x []float32)             { norm(x, m.start, x) }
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

func rotate(x, sin, cos []float32) {
	const scale = float32(0.3535533905932738)
	for j := range 32 {
		a, b := x[j], x[j+32]
		x[j] = (a*cos[j] - b*sin[j]) * scale
		x[j+32] = (b*cos[j+32] + a*sin[j+32]) * scale
	}
}

func (l layer) attention(q, y []float32, mask []int64, last bool) {
	var sin, cos [64]float32
	n := len(mask)
	for j := range n {
		for d, f := range l.freq {
			s, c := math.Sincos(float64(float32(j) * f))
			sin[d], sin[d+32] = float32(s), float32(s)
			cos[d], cos[d+32] = float32(c), float32(c)
		}
		for h := 0; h < 512; h += 64 {
			rotate(q[j*768+h:], sin[:], cos[:])
		}
	}
	attend(q, y, mask, last, l.local, false)
}

type Response struct {
	Order  []int
	Logits []float32
	Scores []float64
}

func finish(v []float32) Response {
	scores := make([]float64, len(v))
	for i, x := range v {
		scores[i] = Probability(x)
	}
	return Response{Rank(v), v, scores}
}

func (t *Tokenizer) batch(ctx context.Context, q Request) (ids, mask []int64, n int) {
	deadline, limited := ctx.Deadline()
	rows := make([][]int64, len(q.Docs))
	var query []int64
	for i, d := range q.Docs {
		if ctx.Err() != nil || limited && !time.Now().Before(deadline) {
			return nil, nil, 0
		}
		if i == 0 {
			query = t.encode(q.Query)
		}
		rows[i] = pair(query, t.encode(d))
		n = max(n, len(rows[i]))
	}
	return padded(rows, n, 3)
}
func (t *Tokenizer) Pair(query, doc string) []int64 {
	return pair(t.encode(query), t.encode(doc))
}

func pair(a, b []int64) []int64 {
	for len(a)+len(b) > 252 {
		if len(a) > len(b) {
			a = a[:len(a)-1]
		} else {
			b = b[:len(b)-1]
		}
	}
	ids := make([]int64, 1, 4+len(a)+len(b))
	ids[0] = 1
	ids = append(ids, a...)
	ids = append(ids, 2, 1)
	ids = append(ids, b...)
	return append(ids, 2)
}
func (t *Tokenizer) text(s string, out []int64) []int64 {
	return t.segment(strings.ReplaceAll(s, " ", "▁"), out)
}
