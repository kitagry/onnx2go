//go:build !goexperiment.simd || !amd64.v4

package model

func softmaxBlocks(x, y []float32, peak float32, sum *[16]float32) int { return 0 }

func shortSoftmax(x, y []float32, n int) bool { return false }
