//go:build !goexperiment.simd || !arm64

package model

func tiledMatMul(a, b Tensor, pool ...*workspace) (Tensor, bool) { return Tensor{}, false }
