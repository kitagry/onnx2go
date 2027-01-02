package model

import "math"

func simplifiedLayerNormalization(x, scale Tensor, epsilon float32) Tensor {
	require(len(x.Shape) > 0, "SimplifiedLayerNormalization rank")
	width := x.Shape[len(x.Shape)-1]
	require(len(scale.Shape) == 1 && scale.Shape[0] == width, "SimplifiedLayerNormalization scale")
	y := allocate[float32](x.Shape)
	for i := 0; i < len(x.Data); i += width {
		row := x.Data[i : i+width]
		if width < 16 {
			var sum float32
			for _, v := range row {
				sum += float32(v * v)
			}
			den := float32(math.Sqrt(float64(sum/float32(width) + epsilon)))
			for j, v := range row {
				y.Data[i+j] = (v / den) * scale.Data[j]
			}
			continue
		}
		// Match the ONNX Runtime CPU reduction order, including separately rounded four-element tails.
		var sums [8]float32
		j := 0
		for ; j+8 <= width; j += 8 {
			for k, v := range row[j : j+8] {
				sums[k] = float32(math.FMA(float64(v), float64(v), float64(sums[k])))
			}
		}
		for step := 4; step > 0; step /= 2 {
			for k := range step {
				sums[k] += sums[k+step]
			}
		}
		sum := sums[0]
		if j+4 <= width {
			for _, v := range row[j : j+4] {
				sum += float32(v * v)
			}
			j += 4
		}
		for _, v := range row[j:] {
			sum = float32(math.FMA(float64(v), float64(v), float64(sum)))
		}
		inv := 1 / float32(math.Sqrt(float64(sum/float32(width)+epsilon)))
		for k, v := range row {
			y.Data[i+k] = float32(v*inv) * scale.Data[k]
		}
	}
	return y
}
