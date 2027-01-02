package model

import (
	"math"
	"slices"
)

func fusedLayerNorm(x, scale, bias, epsilon Tensor, pool *workspace) Tensor {
	require(len(x.Shape) > 0, "axis out of range")
	n := x.Shape[len(x.Shape)-1]
	shape := slices.Clone(x.Shape)
	if n == 1 {
		shape[len(shape)-1] = len(scale.Data)
	}
	width := shape[len(shape)-1]
	compatible := len(scale.Data) == 1 || len(scale.Data) == width
	y := allocate[float32](shape, pool)
	for i, start := 0, 0; i < len(x.Data); i, start = i+n, start+width {
		row := x.Data[i : i+n]
		dst := y.Data[start : start+width]
		var sum float64
		for _, v := range row {
			sum += float64(v)
		}
		mean := float32(sum / float64(n))
		var squares float64
		for j, v := range row {
			d := v - mean
			dst[j] = d
			squares += float64(float32(d * d))
		}
		variance := float32(squares/float64(n)) + epsilon.Data[0]
		require(variance <= math.MaxFloat32, "nonfinite value")
		if !compatible {
			continue
		}
		root := float32(math.Sqrt(float64(variance)))
		if n == 1 && width > 1 {
			for j := 1; j < width; j++ {
				dst[j] = dst[0]
			}
		}
		if len(scale.Data) == 1 {
			for j, d := range dst {
				dst[j] = float32((d/root)*scale.Data[0]) + bias.Data[0]
			}
		} else {
			for j, d := range dst {
				dst[j] = float32((d/root)*scale.Data[j]) + bias.Data[j]
			}
		}
	}
	require(compatible, "incompatible broadcast")
	return y
}
