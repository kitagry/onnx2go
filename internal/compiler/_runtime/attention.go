//go:build goexperiment.simd && amd64.v3

package main

import "math"

func finite(x float32) bool      { return math.Float32bits(x)&0x7f800000 != 0x7f800000 }
func norm(x, scale, y []float32) { normalize(x, scale, nil, y) }
func window(mask []int64, j int) (int, int, bool) {
	lo, hi := max(0, j-64), min(len(mask), j+65)
	for _, v := range mask[lo:hi] {
		if v != 0 {
			return lo, hi, false
		}
	}
	// An entirely masked row gives every position the same softmax weight.
	return 0, len(mask), true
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
	n := len(mask)
	var keys [][headWidth][block]float32
	var values [][headWidth]float32
	if maxLength > 512 {
		keys = make([][headWidth][block]float32, (n+block-1)/block)
		values = make([][headWidth]float32, n)
	} else {
		var k [maxLength / block][headWidth][block]float32
		var v [maxLength][headWidth]float32
		keys, values = k[:], v[:]
	}
	var scores [maxLength]float32
	for h := startHead * headWidth; h < endHead*headWidth; h += headWidth {
		var uniform []float32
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
				var empty bool
				lo, hi, empty = window(mask, j)
				if maxLength > 512 && empty {
					dst := y[j*width+h:][:headWidth]
					if uniform != nil {
						copy(dst, uniform)
						continue
					}
					uniform = dst
				}
			}
			start, end := lo/lanes*lanes, (hi+lanes-1)/lanes*lanes
			if maxLength > 512 && scale && local {
				start = lo / 16 * 16
			}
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
					v0, v1, v2, v3 = scaleScore(v0), scaleScore(v1), scaleScore(v2), scaleScore(v3)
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
			if maxLength <= 512 {
				vectorAV(values[lo:hi], scores[lo:hi], y[j*width+h:])
				continue
			}
			dst := y[j*width+h:][:headWidth]
			endAV := min(hi, (lo/256+1)*256)
			vectorAV(values[lo:endAV], scores[lo:endAV], dst)
			for base := endAV; base < hi; base += 256 {
				var tmp [headWidth]float32
				stop := min(hi, base+256)
				vectorAV(values[base:stop], scores[base:stop], tmp[:])
				for i, v := range tmp {
					dst[i] += v
				}
			}
		}
	}
}
