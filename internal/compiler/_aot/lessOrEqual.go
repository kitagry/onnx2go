package model

func lessOrEqual[T float32 | int64](x, y tensor[T]) tensor[bool] {
	return binaryOp(x, y, func(a, b T) bool { return a <= b })
}
