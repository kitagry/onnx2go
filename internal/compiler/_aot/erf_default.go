//go:build !goexperiment.simd || (!amd64.v4 && !arm64)

package model

func erfBlocks(x, y []float32) int { return 0 }
