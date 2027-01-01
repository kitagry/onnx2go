//go:build !goexperiment.simd || !amd64.v4

package model

func squaredDeviations(row []float32, mean float32) ([8]float32, int)        { return [8]float32{}, 0 }
func normalizeBlocks(row, scale, bias, dst []float32, mean, inv float32) int { return 0 }
