package model

func expand[T scalar](x tensor[T], dims IntTensor) tensor[T] {
	y := allocate[T](broadcast(x.Shape, dimensions(dims)))
	for i := range y.Data {
		y.Data[i] = x.Data[offset(i, y.Shape, x.Shape)]
	}
	return y
}
