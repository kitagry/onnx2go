package model

import "math"

func cos(a tensor[float32]) tensor[float32] {
	y := allocate[float32](a.Shape)
	for i, x := range a.Data {
		if x >= -8192 && x <= 8192 {
			_, v := rotaryAngles(x)
			y.Data[i] = v
			continue
		}
		y.Data[i] = float32(math.Cos(float64(x)))
	}
	return y
}
