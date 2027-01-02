//go:build goexperiment.simd && amd64.v3 && !amd64.v4

package model

import (
	"math"
	"simd/archsimd"
)

func rowProduct(a, b, p []float32) {
	n := len(p)
	if n < 4 {
		scalarRow(a, b, p)
		return
	}
	for i, x := range a {
		row := b[i*n:][:n]
		v := archsimd.BroadcastFloat64x4(float64(x))
		j := 0
		for ; j+4 <= n; j += 4 {
			w := archsimd.LoadFloat32x4(row[j:]).ConvertToFloat64()
			acc := archsimd.LoadFloat32x4(p[j:]).ConvertToFloat64()
			v.MulAdd(w, acc).ConvertToFloat32().Store(p[j:])
		}
		for ; j < n; j++ {
			p[j] = float32(math.FMA(float64(x), float64(row[j]), float64(p[j])))
		}
	}
}
