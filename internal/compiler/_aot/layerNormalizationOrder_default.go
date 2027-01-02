//go:build !arm64

package model

func orderedNormalize(row, scale, bias, dst []float32, epsilon float32) bool { return false }
