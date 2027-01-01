package model

import "math"

func fma(x, y, z float32) float32 { return float32(math.FMA(float64(x), float64(y), float64(z))) }
func exponential(x float32, c [4]float32) float32 {
	if x < -87 {
		return float32(math.Exp(float64(x)))
	}
	n := fma(x, math.Log2E, 12582912) - 12582912
	r := fma(n, -.693145752, x)
	r = fma(n, -1.42860677e-6, r)
	p := fma(r, c[0], c[1])
	p = fma(r, p, c[2])
	p = fma(r, p, c[3])
	p = fma(r, p, 0x1.fffff6p-2)
	p = fma(r, p, 1)
	return fma(r, p, 1) * math.Float32frombits(uint32(int(n)+127)<<23)
}
