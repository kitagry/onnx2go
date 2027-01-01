//go:build goexperiment.simd && amd64.v4

package model

import "simd/archsimd"

func multiplyRow(a, b, p []float32) {
	n := len(p)
	if n < 16 {
		scalarRow(a, b, p)
		return
	}
	for j := 0; j < n; j += 16 {
		col := min(j, n-16)
		var acc archsimd.Float32x16
		for i, x := range a {
			acc = archsimd.BroadcastFloat32x16(x).MulAdd(archsimd.LoadFloat32x16(b[i*n+col:]), acc)
		}
		acc.Store(p[col:])
	}
}
