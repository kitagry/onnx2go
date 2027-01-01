//go:build goexperiment.simd && amd64.v4

package model

import "simd/archsimd"

func scaleErfBlocks(x, dst []float32, factor float32) int {
	v := archsimd.BroadcastFloat32x16(factor)
	i := 0
	for ; i+16 <= len(x); i += 16 {
		archsimd.LoadFloat32x16(x[i:]).Mul(v).Store(dst[i:])
	}
	return i
}
