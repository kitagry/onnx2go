package model

func mul[T float32 | int64](x, y tensor[T], pool ...*workspace) tensor[T] {
	if z, ok := flatProduct(x, y, pool...); ok {
		return z
	}
	return binaryOp(x, y, func(a, b T) T { return a * b }, pool...)
}
