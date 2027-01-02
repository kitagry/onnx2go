package model

import "math"

func pow(x, y Tensor, pool ...*workspace) Tensor {
	return binaryOp(x, y, func(a, b float32) float32 { return float32(math.Pow(float64(a), float64(b))) }, pool...)
}
