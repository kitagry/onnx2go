package model

func sub[T float32 | int64](x, y tensor[T]) tensor[T] {
	return binaryOp(x, y, func(a, b T) T { return a - b })
}
