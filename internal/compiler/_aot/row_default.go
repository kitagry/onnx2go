//go:build !goexperiment.simd || !amd64.v3

package model

func rowProduct(a, b, p []float32) { scalarRow(a, b, p) }
