//go:build goexperiment.simd && amd64.v3

package main

import "math"

func rotate(x, sin, cos []float32) {
	const scale = float32(0.3535533905932738)
	for j := range 32 {
		a, b := x[j], x[j+32]
		x[j] = (a*cos[j] - b*sin[j]) * scale
		x[j+32] = (b*cos[j+32] + a*sin[j+32]) * scale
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

func finite(x float32) bool { return math.Float32bits(x)&0x7f800000 != 0x7f800000 }
func norm(x, scale, y []float32) {
	for i := 0; i < len(x); i += 256 {
		var mean, sq float32
		for _, v := range x[i : i+256] {
			mean += v
		}
		mean /= 256
		for j, v := range x[i : i+256] {
			d := v - mean
			y[i+j] = d
			sq += d * d
		}
		den := float32(math.Sqrt(float64(sq/256 + 1e-5)))
		for j, v := range y[i : i+256] {
			y[i+j] = v / den * scale[j]
		}
	}
}

func (l layer) attention(q, y []float32, mask []int64, last bool) {
	var sin, cos [64]float32
	var keys [64 * 256]float32
	var scores [256]float32
	n := len(mask)
	stride := (n + lanes - 1) / lanes * lanes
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
	for h := 0; h < 256; h += 64 {
		src := q[h:]
		for j := range n {
			for d, k := range src[j*768+256 : j*768+320] {
				keys[d*stride+j] = k
			}
		}
		for j := range n {
			if last && j > 0 {
				break
			}
			row := src[j*768 : j*768+64]
			for k := 0; k < stride; k += lanes {
				var v vector
				for d, a := range row {
					v = splat(a).MulAdd(loadVec(keys[d*stride+k:]), v)
				}
				v.Store(scores[k:])
			}
			for k, m := range mask {
				if m == 0 || l.local && (k > j+64 || j > k+64) {
					scores[k] = -math.MaxFloat32
				}
			}
			for k := n; k < stride; k++ {
				scores[k] = -math.MaxFloat32
			}
			softmax(scores[:stride], n)
			vectorAV(src, scores[:n], y[j*256+h:])
		}
	}
}
