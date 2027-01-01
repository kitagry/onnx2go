//go:build goexperiment.simd && amd64.v4

package model

import "simd/archsimd"

type rowBuffer [4 * 64]float32

func (buf *rowBuffer) partial(m, n int) []float32 {
	if m >= 4 && n >= 16 && n <= 64 {
		return buf[:4*n]
	}
	return make([]float32, n)
}

func rowProduct(a, b, p []float32, k, n, length int) {
	if len(p) > n {
		fourRows(a, b, p, k, n, length)
		return
	}
	a = a[:length]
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

func fourRows(a, b, p []float32, k, n, length int) {
	for j := 0; j < n; j += 16 {
		col := min(j, n-16)
		var acc0, acc1, acc2, acc3 archsimd.Float32x16
		for t := range length {
			weight := archsimd.LoadFloat32x16(b[t*n+col:])
			acc0 = archsimd.BroadcastFloat32x16(a[t]).MulAdd(weight, acc0)
			acc1 = archsimd.BroadcastFloat32x16(a[k+t]).MulAdd(weight, acc1)
			acc2 = archsimd.BroadcastFloat32x16(a[2*k+t]).MulAdd(weight, acc2)
			acc3 = archsimd.BroadcastFloat32x16(a[3*k+t]).MulAdd(weight, acc3)
		}
		acc0.Store(p[col:])
		acc1.Store(p[n+col:])
		acc2.Store(p[2*n+col:])
		acc3.Store(p[3*n+col:])
	}
}
