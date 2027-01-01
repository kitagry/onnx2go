package model

func div[T float32 | int64](x, y tensor[T], pool ...*workspace) tensor[T] {
	return binaryOp(x, y, func(a, b T) T { require(b != 0, "division by zero"); return a / b }, pool...)
}
