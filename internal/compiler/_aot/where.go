package model

func where[T scalar](c BoolTensor, a, b tensor[T]) tensor[T] {
	y := allocate[T](broadcast(c.Shape, broadcast(a.Shape, b.Shape)))
	for i := range y.Data {
		x := b
		if c.Data[offset(i, y.Shape, c.Shape)] {
			x = a
		}
		y.Data[i] = x.Data[offset(i, y.Shape, x.Shape)]
	}
	return y
}
