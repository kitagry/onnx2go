//go:build !goexperiment.simd || !amd64.v4

package model

func multiplyRow(a, b, p []float32) { scalarRow(a, b, p) }
