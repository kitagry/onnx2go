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
		require(variance.Data[j] >= 0, "negative variance")
		std := float32(math.Sqrt(float64(variance.Data[j] + epsilon)))
		factor := scale.Data[j] * (1 / std)
		offset := bias.Data[j] - float32(mean.Data[j]*factor)
		for i := j; i < len(x.Data); i += n {
			y.Data[i] = float32(x.Data[i]*factor) + offset
		}
	}
	return y
}
