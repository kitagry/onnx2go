//go:build goexperiment.simd && amd64.v3 && !e5

package main

import (
	"context"
	"math"
	"slices"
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

const maxLength, maxBatch, expansion = 256, 10, 8
const tokenizerHash = "0a94ac9a0a02c067bdef25b72ae9f4ee33f48f552e55988d444f6d25eeb1d062"
const vocabSize = 102400

func (m *Model) lookup(dst []float32, id, pos, _ int) { copy(dst, m.embed[id*width:(id+1)*width]) }
func (m *Model) normalize(x []float32)                { norm(x, m.start, x) }
func (l *layer) apply(ctx context.Context, workers int, mask []int64, n int, spans []int, last bool, x, z, y, q []float32) error {
	if e := ctx.Err(); e != nil {
		return e
	}
	l.projectRows(workers, x, z, q)
	l.rotateBatch(q, spans)
	batchAttention(ctx, workers, q, z, mask, n, spans, last, l.local)
	if err := ctx.Err(); err != nil {
		return err
	}
	if last {
		pos := 0
		for b, size := range spans {
			copy(x[b*width:], x[pos*width:(pos+1)*width])
			pos += size
		}
		r := (len(spans) + 3) / 4 * 4 * 256
		x, z, y, q = x[:r], z[:r], y[:r], q[:8*r]
		workers = 1
	}
	l.feedRows(ctx, workers, x, z, y, q)
	return ctx.Err()
}

func batchAttention(ctx context.Context, workers int, q, z []float32, mask []int64, n int, spans []int, last, local bool) {
	run := func(lo, hi int) {
		pos := 0
		for b, size := range spans {
			if ctx.Err() != nil {
				return
			}
			dst := pos
			if last {
				dst = b
			}
			attendHeads(q[pos*3*width:], z[dst*width:], mask[b*n:b*n+size], last, local, false, lo, hi)
			pos += size
		}
	}
	if workers == 1 {
		run(0, width/headWidth)
		return
	}
	parallel(workers, width/headWidth, run)
}

func (l layer) project(x, z, q []float32) {
	in := x
	if l.pre != nil {
		norm(x, l.pre, z)
		in = z
	}
	qkv(in, l.q, nil, q)
}
func (l layer) feedForward(ctx context.Context, x, z, y, q []float32) {
	proj(z, l.p, x, y)
	norm(y, l.scale, z)
	if ctx.Err() != nil {
		return
	}
	wi(z, l.a, nil, q)
	q = gated(q)
	wo(q, l.b, y, x)
}
func Probability(v float32) float64 { return 1 / (1 + math.Exp(-float64(v))) }

func rotate(x, sin, cos []float32) {
	scale := splat(0.3535533905932738)
	for j := 0; j < 32; j += lanes {
		a, b := loadVec(x[j:]), loadVec(x[j+32:])
		s, c := loadVec(sin[j:]), loadVec(cos[j:])
		a.Mul(c).Sub(b.Mul(s)).Mul(scale).Store(x[j:])
		b.MulAdd(c, a.Mul(s)).Mul(scale).Store(x[j+32:])
	}
}

func (l layer) rotateBatch(q []float32, spans []int) {
	var sin, cos [32]float32
	for j := range slices.Max(spans) {
		for d, f := range l.freq {
			s, c := math.Sincos(float64(float32(j) * f))
			sin[d], cos[d] = float32(s), float32(c)
		}
		pos := 0
		for _, size := range spans {
			if j < size {
				for h := 0; h < 512; h += 64 {
					rotate(q[(pos+j)*768+h:], sin[:], cos[:])
				}
			}
			pos += size
		}
	}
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
