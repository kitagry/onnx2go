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

func finite(x float32) bool      { return math.Float32bits(x)&0x7f800000 != 0x7f800000 }
func norm(x, scale, y []float32) { normalize(x, scale, nil, y) }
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

func window(mask []int64, j int) (int, int) {
	lo, hi := max(0, j-64), min(len(mask), j+65)
	for _, v := range mask[lo:hi] {
		if v != 0 {
			return lo, hi
		}
	}
	// An entirely masked row gives every position the same softmax weight.
	return 0, len(mask)
}

func attend(q, y []float32, mask []int64, last, local, scale bool) {
	attendHeads(q, y, mask, last, local, scale, 0, width/headWidth)
}
func attention(workers int, q, y []float32, mask []int64, last, local, scale bool) {
	if workers == 1 {
		attend(q, y, mask, last, local, scale)
		return
	}
	parallel(workers, width/headWidth, func(lo, hi int) {
		attendHeads(q, y, mask, last, local, scale, lo, hi)
	})
}
func attendHeads(q, y []float32, mask []int64, last, local, scale bool, startHead, endHead int) {
	const block = 4 * lanes
	var keys [maxLength / block][headWidth][block]float32
	var values [maxLength][headWidth]float32
	var scores [maxLength]float32
	n := len(mask)

	for h := startHead * headWidth; h < endHead*headWidth; h += headWidth {
		src := q[h:]
		for j := range n {
			copy(values[j][:], src[j*3*width+2*width:j*3*width+2*width+headWidth])
			for d, k := range src[j*3*width+width : j*3*width+width+headWidth] {
				keys[j/block][d][j%block] = k
			}
		}
		for j := range n {
			if last && j > 0 {
				break
			}
			row := src[j*3*width : j*3*width+headWidth]
			lo, hi := 0, n
			if local {
				lo, hi = window(mask, j)
			}
			start, end := lo/lanes*lanes, (hi+lanes-1)/lanes*lanes
			for b := start / block; b*block < end; b++ {
				var v0, v1, v2, v3 vector
				panel := &keys[b]
				for d, a := range row {
					x := splat(a)
					v0 = x.MulAdd(loadVec(panel[d][:]), v0)
					v1 = x.MulAdd(loadVec(panel[d][lanes:]), v1)
					v2 = x.MulAdd(loadVec(panel[d][2*lanes:]), v2)
					v3 = x.MulAdd(loadVec(panel[d][3*lanes:]), v3)
				}
				if scale {
					den := splat(float32(math.Sqrt(headWidth)))
					v0, v1, v2, v3 = v0.Div(den), v1.Div(den), v2.Div(den), v3.Div(den)
				}
				dst := scores[b*block : (b+1)*block]
				v0.Store(dst)
				v1.Store(dst[lanes:])
				v2.Store(dst[2*lanes:])
				v3.Store(dst[3*lanes:])
			}
			peak := float32(-math.MaxFloat32)
			for k := start; k < end; k++ {
				if k < lo || k >= hi || mask[k] == 0 || local && (k > j+64 || j > k+64) {
					scores[k] = -math.MaxFloat32
					continue
				}
				if !finite(scores[k]) {
					panic("non-finite attention score")
				}
				peak = max(peak, scores[k])
			}
			softmax(scores[start:end], hi-start, peak)
			vectorAV(values[lo:hi], scores[lo:hi], y[j*width+h:])
		}
	}
}
