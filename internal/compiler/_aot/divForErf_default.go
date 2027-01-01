//go:build !goexperiment.simd || !amd64.v4

package model

func scaleErfBlocks(x, dst []float32, factor float32) int { return 0 }
