package model

func binaryOp[T, U scalar](a, b tensor[T], fn func(T, T) U) tensor[U] {
	y := allocate[U](broadcast(a.Shape, b.Shape))
	for i := range y.Data {
		y.Data[i] = fn(a.Data[offset(i, y.Shape, a.Shape)], b.Data[offset(i, y.Shape, b.Shape)])
	}
	return y
}
