//go:build goexperiment.simd && amd64.v4

package model

import (
	"math"
	"simd/archsimd"
)

func softExp(x archsimd.Float32x8) archsimd.Float32x8 {
	v := archsimd.BroadcastFloat32x8
	f := func(a, b, c archsimd.Float32x8) archsimd.Float32x8 {
		return a.ConvertToFloat64().MulAdd(b.ConvertToFloat64(), c.ConvertToFloat64()).ConvertToFloat32()
	}
	n := f(x, v(math.Log2E), v(12582912)).Sub(v(12582912))
	r := f(n, v(-.693145752), x)
	r = f(n, v(-1.42860677e-6), r)
	p := f(r, v(0x1.694p-10), v(0x1.125edcp-7))
	p = f(r, p, v(0x1.555b5ap-5))
	p = f(r, p, v(0x1.555450p-3))
	p = f(r, p, v(0x1.fffff6p-2))
	p = f(r, p, v(1))
	return f(r, p, v(1)).Mul(n.Add(v(127)).ConvertToUint32().ShiftAllLeft(23).AsFloat32x8())
}

func softmaxBlocks(x, y []float32, peak float32, sum *[16]float32) int {
	v := archsimd.BroadcastFloat32x8
	var totals archsimd.Float32x16
	i := 0
	for ; i+16 <= len(x); i += 16 {
		for j := i; j < i+16; j += 8 {
			d := archsimd.LoadFloat32x8(x[j:]).Sub(v(peak))
			mask := d.Less(v(-87)).ToBits()
			softExp(d.Max(v(-87))).Store(y[j:])
			if mask != 0 {
				for k := j; k < j+8; k++ {
					if x[k]-peak < -87 {
						y[k] = float32(math.Exp(float64(x[k] - peak)))
					}
				}
			}
		}
		totals = totals.Add(archsimd.LoadFloat32x16(y[i:]))
	}
	totals.StoreArray(sum)
	return i
}
