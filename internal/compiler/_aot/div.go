package model

import "math"

func div[T float32 | int64](x, y tensor[T]) tensor[T] {
	if b, ok := any(y.Data).([]float32); ok && len(b) == 1 && math.Abs(float64(b[0])) >= 1 {
		inv := T(1 / b[0])
		return binaryOp(x, y, func(a, _ T) T { return a * inv })
	}
	return binaryOp(x, y, func(a, b T) T { require(b != 0, "division by zero"); return a / b })
}
