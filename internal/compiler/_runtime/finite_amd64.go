//go:build goexperiment.simd && amd64.v3 && !e5

package main

import "math"

func allFinite(x vector) bool {
	return x.Abs().LessEqual(splat(math.MaxFloat32)).ToBits() == (1<<lanes)-1
}
