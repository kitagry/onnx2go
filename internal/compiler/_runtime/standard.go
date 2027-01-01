//go:build !bge

package main

import "math"

func scaleScore(v vector) vector { return v.Div(splat(float32(math.Sqrt(headWidth)))) }

func activation(q []float32) {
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
