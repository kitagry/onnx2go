//go:build !goexperiment.simd || !amd64.v4

package model

type rowBuffer [0]float32

func (*rowBuffer) partial(m, n int) []float32 { return make([]float32, n) }

func rowProduct(a, b, p []float32, k, n, length int) { scalarRow(a[:length], b, p) }
