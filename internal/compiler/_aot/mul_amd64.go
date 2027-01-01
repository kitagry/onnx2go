//go:build goexperiment.simd && amd64.v4

package model

import "simd/archsimd"

func flatProduct[T float32 | int64](x, y tensor[T], pool ...*workspace) (tensor[T], bool) {
	return flatBinary(x, y, archsimd.Float32x16.Mul, func(a, b float32) float32 { return a * b }, pool...)
}
