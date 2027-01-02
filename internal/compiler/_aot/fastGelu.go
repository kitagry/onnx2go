package model

import "math"

func fastGelu(x Tensor) Tensor {
	y := allocate[float32](x.Shape)
	for i, v := range x.Data {
		t := float64(v)
		y.Data[i] = float32(0.5 * t * (1 + math.Tanh(t*(0.7978845608+0.0356774081*t*t))))
	}
	return y
}
