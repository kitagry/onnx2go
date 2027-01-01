//go:build !goexperiment.simd || !amd64.v4

package model

func finiteBlocks(data []float32) int { return 0 }
