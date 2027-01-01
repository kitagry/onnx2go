package model

import "math"

func sqrt(a tensor[float32]) tensor[float32] {
	y := allocate[float32](a.Shape)
	for i, x := range a.Data {
		y.Data[i] = float32(math.Sqrt(float64(x)))
	}
	return y
}
