package model

func mul[T float32 | int64](x, y tensor[T]) tensor[T] {
	if z, ok := flatProduct(x, y); ok {
		return z
	}
	return binaryOp(x, y, func(a, b T) T { return a * b })
}
