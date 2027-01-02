package model

import "math"

func batchNormalization(x, scale, bias, mean, variance Tensor, epsilon float32, pool ...*workspace) Tensor {
	require(len(x.Shape) == 2, "BatchNormalization rank")
	n := x.Shape[1]
	for _, p := range []Tensor{scale, bias, mean, variance} {
		require(len(p.Shape) == 1 && p.Shape[0] == n, "BatchNormalization parameters")
	}
	y := allocate[float32](x.Shape, pool...)
	for j := range n {
		factor := float64(scale.Data[j]) / math.Sqrt(float64(variance.Data[j])+float64(epsilon))
		for i := j; i < len(x.Data); i += n {
			y.Data[i] = float32((float64(x.Data[i])-float64(mean.Data[j]))*factor + float64(bias.Data[j]))
		}
	}
	return y
}
