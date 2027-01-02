//go:build !arm64

package model

func orderedSoftmax(row, dst []float32, peak float32) bool { return false }
