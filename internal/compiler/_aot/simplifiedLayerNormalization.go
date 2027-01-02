package model

import "math"

func simplifiedLayerNormalization(x, scale Tensor, epsilon float32) Tensor {
	require(len(x.Shape) > 0, "SimplifiedLayerNormalization rank")
	width := x.Shape[len(x.Shape)-1]
	require(len(scale.Shape) == 1 && scale.Shape[0] == width, "SimplifiedLayerNormalization scale")
	y := allocate[float32](x.Shape)
	for i := 0; i < len(x.Data); i += width {
		row := x.Data[i : i+width]
		var sum float32
		for _, v := range row {
			sum += v * v
		}
		den := float32(math.Sqrt(float64(sum/float32(width) + epsilon)))
		for j, v := range row {
			y.Data[i+j] = (v / den) * scale.Data[j]
		}
	}
	return y
}
