//go:build !bge

package main

import "math"

func scaleScore(v vector) vector { return v.Div(splat(float32(math.Sqrt(headWidth)))) }

func activation(q []float32) {
	for ; width == 384 && len(q) >= lanes; q = q[lanes:] {
		v := loadVec(q)
		x := v.Div(splat(math.Sqrt2))
		u := x.Abs().Min(splat(4))
		// Fit erf(u)/u near zero and the fourth root of erfc(u) in the tail to retain float32 precision.
		z := u.Mul(u)
		p := splat(7.8824974e-05)
		p = z.MulAdd(p, splat(-0.0008018855))
		p = z.MulAdd(p, splat(0.005189312))
		p = z.MulAdd(p, splat(-0.026854329))
		p = z.MulAdd(p, splat(0.11283597))
		p = z.MulAdd(p, splat(-0.37612626))
		p = z.MulAdd(p, splat(1.1283791))

		t := u.Sub(splat(1.5))
		r := splat(-1.5417511e-6)
		r = t.MulAdd(r, splat(2.0944635e-05))
		r = t.MulAdd(r, splat(-9.1409354e-05))
		r = t.MulAdd(r, splat(-2.0185142e-05))
		r = t.MulAdd(r, splat(0.0012580903))
		r = t.MulAdd(r, splat(-0.0016143103))
		r = t.MulAdd(r, splat(-0.012495854))
		r = t.MulAdd(r, splat(0.032956235))
		r = t.MulAdd(r, splat(0.06932969))
		r = t.MulAdd(r, splat(-0.37638503))
		r = t.MulAdd(r, splat(0.42907524))

		r = r.Mul(r)
		e := u.Mul(p).IfElse(u.Less(splat(1)), splat(1).Sub(r.Mul(r)))
		e = e.Mul(splat(-1)).IfElse(x.Less(splat(0)), e)
		v.Mul(splat(1).Add(e)).Mul(splat(.5)).Store(q)
	}
	for i, v := range q {
		q[i] = v * (1 + float32(math.Erf(float64(v/float32(math.Sqrt2))))) * .5
	}
}

func expNegative(x vector) vector {
	u := x.Max(splat(-87))
	n := nearest(u.Mul(splat(math.Log2E)))
	r := n.MulAdd(splat(-math.Ln2), u)
	r = n.MulAdd(splat(1.9046543e-9), r)
	p := r.MulAdd(splat(1.0/5040), splat(1.0/720))
	p = r.MulAdd(p, splat(1.0/120))
	p = r.MulAdd(p, splat(1.0/24))
	p = r.MulAdd(p, splat(1.0/6))
	p = r.MulAdd(p, splat(.5))
	p = r.MulAdd(p, splat(1))
	return r.MulAdd(p, splat(1)).Mul(pow2(n)).Masked(x.GreaterEqual(splat(-87)))
}

func softmax(scores []float32, n int, peak float32) {
	for j := 0; j < len(scores); j += lanes {
		expNegative(loadVec(scores[j:]).Sub(splat(peak))).Store(scores[j:])
	}
	var total float32
	for _, v := range scores[:n] {
		total += v
	}
	for j := 0; j < len(scores); j += lanes {
		loadVec(scores[j:]).Div(splat(total)).Store(scores[j:])
	}
}

func normalize(x, scale, bias, y []float32) {
	for i := 0; i < len(x); i += width {
		var mean, sq float32
		for _, v := range x[i : i+width] {
			mean += v
		}
		mean /= width
		for _, v := range x[i : i+width] {
			d := v - mean
			sq += d * d
		}
		den := float32(math.Sqrt(float64(sq/width + epsilon)))
		for j := 0; j < width; j += lanes {
			v := loadVec(x[i+j:]).Sub(splat(mean)).Div(splat(den)).Mul(loadVec(scale[j:]))
			if bias != nil {
				v = v.Add(loadVec(bias[j:]))
			}
			v.Store(y[i+j:])
		}
	}
}
