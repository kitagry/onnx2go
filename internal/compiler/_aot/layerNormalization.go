package model

import "math"

func layerNormalization(x, scale, bias Tensor, dim int64, epsilon float32) Tensor {
	require(dim == -1 || dim == int64(len(x.Shape)-1), "expected last axis")
	require(len(x.Shape) > 0, "LayerNormalization rank")
	n := x.Shape[len(x.Shape)-1]
	require(len(scale.Shape) == 1 && len(scale.Data) == n && (bias.Data == nil || len(bias.Shape) == 1 && len(bias.Data) == n), "LayerNormalization parameters")
	y := allocate[float32](x.Shape)
	for i := 0; i < len(x.Data); i += n {
		row := x.Data[i:][:n]
		var sum float64
		for _, v := range row {
			sum += float64(v)
		}
		mean := float32(sum / float64(n))
		var squares [8]float32
		for j, v := range row {
			d := float64(v - mean)
			squares[j%8] = float32(math.FMA(d, d, float64(squares[j%8])))
		}
		for step := 4; step > 0; step /= 2 {
			for j := range step {
				squares[j] += squares[j+step]
			}
		}
		variance := squares[0]/float32(n) + epsilon
		if n > 4096 || math.IsInf(float64(variance), 0) {
			avg := sum / float64(n)
			var sq float64
			for _, v := range row {
				d := float64(v) - avg
				sq += d * d
			}
			inv := 1 / math.Sqrt(sq/float64(n)+float64(epsilon))
			for j, v := range row {
				y.Data[i+j] = float32((float64(v)-avg)*inv) * scale.Data[j]
				if bias.Data != nil {
					y.Data[i+j] += bias.Data[j]
				}
			}
			continue
		}
		inv := 1 / float32(math.Sqrt(float64(variance)))
		for j, v := range row {
			y.Data[i+j] = (v - mean) * inv * scale.Data[j]
			if bias.Data != nil {
				y.Data[i+j] += bias.Data[j]
			}
		}
	}
	return y
}
