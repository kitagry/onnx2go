//go:build goexperiment.simd && amd64.v3

package main

import "math"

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

func softmax(scores []float32, n int) {
	peak := scores[0]
	for _, v := range scores[:n] {
		if !finite(v) {
			panic("non-finite attention score")
		}
		peak = max(peak, v)
	}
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

func finite(x float32) bool      { return math.Float32bits(x)&0x7f800000 != 0x7f800000 }
func norm(x, scale, y []float32) { normalize(x, scale, nil, y) }
func normalize(x, scale, bias, y []float32) {
	for i := 0; i < len(x); i += width {
		var mean, sq float32
		for _, v := range x[i : i+width] {
			mean += v
		}
		mean /= width
		for j, v := range x[i : i+width] {
			d := v - mean
			y[i+j] = d
			sq += d * d
		}
		den := float32(math.Sqrt(float64(sq/width + epsilon)))
		for j, v := range y[i : i+width] {
			y[i+j] = v / den * scale[j]
			if bias != nil {
				y[i+j] += bias[j]
			}
		}
	}
}

func attend(q, y []float32, mask []int64, last, local, scale bool) {
	var keys [headWidth * maxLength]float32
	var scores [maxLength]float32
	n := len(mask)
	stride := (n + lanes - 1) / lanes * lanes
	for h := 0; h < width; h += headWidth {
		src := q[h:]
		for j := range n {
			for d, k := range src[j*3*width+width : j*3*width+width+headWidth] {
				keys[d*stride+j] = k
			}
		}
		for j := range n {
			if last && j > 0 {
				break
			}
			row := src[j*3*width : j*3*width+headWidth]
			for k := 0; k < stride; k += lanes {
				var v vector
				for d, a := range row {
					v = splat(a).MulAdd(loadVec(keys[d*stride+k:]), v)
				}
				if scale {
					v = v.Div(splat(float32(math.Sqrt(headWidth))))
				}
				v.Store(scores[k:])
			}
			for k, m := range mask {
				if m == 0 || local && (k > j+64 || j > k+64) {
					scores[k] = -math.MaxFloat32
				}
			}
			for k := n; k < stride; k++ {
				scores[k] = -math.MaxFloat32
			}
			softmax(scores[:stride], n)
			vectorAV(src, scores[:n], y[j*width+h:])
		}
	}
}
