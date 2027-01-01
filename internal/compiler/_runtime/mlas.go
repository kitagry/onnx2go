//go:build bge

package main

import "math"

func exponential(x vector, erf bool) vector {
	u := x.Max(splat(-87))
	bias := splat(12582912)
	n := u.MulAdd(splat(math.Log2E), bias).Sub(bias)
	r := n.MulAdd(splat(-.693145752), u)
	r = n.MulAdd(splat(-1.42860677e-6), r)
	var p vector
	if erf {
		p = r.MulAdd(splat(1.38319808e-3), splat(8.37550033e-3))
		p = r.MulAdd(p, splat(4.16689515e-2))
		p = r.MulAdd(p, splat(1.66664466e-1))
	} else {
		p = r.MulAdd(splat(0x1.694p-10), splat(0x1.125edcp-7))
		p = r.MulAdd(p, splat(0x1.555b5ap-5))
		p = r.MulAdd(p, splat(0x1.555450p-3))
	}
	p = r.MulAdd(p, splat(0x1.fffff6p-2))
	p = r.MulAdd(p, splat(1))
	return r.MulAdd(p, splat(1)).Mul(pow2(n)).Masked(x.GreaterEqual(splat(-87)))
}
func activation(q []float32) {
	for i := 0; i < len(q); i += lanes {
		x := loadVec(q[i:])
		z := x.Mul(splat(1 / float32(math.Sqrt2)))
		a := z.Abs().Min(splat(3.925))
		s := a.Mul(a)
		p := s.MulAdd(splat(-5.99104969e-4), splat(4.99339588e-3))
		p = s.MulAdd(p, splat(-2.67667342e-2))
		p = s.MulAdd(p, splat(1.12818025e-1))
		p = s.MulAdd(p, splat(-3.76124859e-1))
		p = s.MulAdd(p, splat(1.28379151e-1))
		p = a.MulAdd(p, a)
		b := a.MulAdd(splat(1.72948930e-5), splat(-3.83208680e-4))
		b = a.MulAdd(b, splat(3.88393435e-3))
		b = a.MulAdd(b, splat(-2.42545605e-2))
		b = a.MulAdd(b, splat(1.06777847e-1))
		b = a.MulAdd(b, splat(6.34846687e-1))
		b = a.MulAdd(b, splat(1.28717512e-1))
		b = a.MulAdd(b, a)
		b = splat(1).Sub(exponential(splat(0).Sub(b), true))
		v := p.IfElse(a.LessEqual(splat(.921875)), b)
		v = v.IfElse(z.GreaterEqual(splat(0)), splat(0).Sub(v))
		x.Mul(splat(.5)).Mul(v.Add(splat(1))).Store(q[i:])
	}
}
func softmax(scores []float32, n int, peak float32) {
	for j := 0; j < len(scores); j += lanes {
		exponential(loadVec(scores[j:]).Sub(splat(peak)), false).Store(scores[j:])
	}
	var a [16]float32
	for i, v := range scores[:n] {
		a[i%16] += v
	}
	for i := range 8 {
		a[i] += a[i+8]
	}
	total := ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]))
	for j := 0; j < len(scores); j += lanes {
		loadVec(scores[j:]).Mul(splat(1 / total)).Store(scores[j:])
	}
}
