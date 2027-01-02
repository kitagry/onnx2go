package model

import "math"

// orderedSoftmax sums four lanes and then the tail, as the generic MLAS kernel does on arm64.
func orderedSoftmax(row, dst []float32, peak float32) bool {
	if len(row) > 4096 {
		return false
	}
	var lanes [4]float32
	blocks := len(row) &^ 3
	for i, v := range row {
		dst[i] = orderedExp(v - peak)
		if i < blocks {
			lanes[i%4] += dst[i]
		}
	}
	sum := (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
	for _, v := range dst[blocks:len(row)] {
		sum += v
	}
	for i := range row {
		dst[i] *= 1 / sum
	}
	return true
}

func orderedExp(x float32) float32 {
	if x < -87 {
		return float32(math.Exp(float64(x)))
	}
	biased := fused(x, math.Log2E, 12582912)
	n := biased - 12582912
	r := fused(n, -.693145752, x)
	r = fused(n, -1.42860677e-6, r)
	p := fused(r, 0x1.694p-10, 0x1.125edcp-7)
	p = fused(r, p, 0x1.555b5ap-5)
	p = fused(r, p, 0x1.555450p-3)
	p = fused(r, p, 0x1.fffff6p-2)
	p = fused(r, p, 1)
	p = fused(r, p, 1)
	return p * math.Float32frombits(math.Float32bits(biased)<<23+0x3f800000)
}
