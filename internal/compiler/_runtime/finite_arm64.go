//go:build goexperiment.simd && arm64 && !e5

package main

import "math"

func allFinite(x vector) bool {
	return x.Abs().ToBits().ReduceMax() <= math.Float32bits(math.MaxFloat32)
}
