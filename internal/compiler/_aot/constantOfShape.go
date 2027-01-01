package model

func constantOfShape[T scalar](dims IntTensor, value tensor[T]) tensor[T] {
	y := allocate[T](dimensions(dims))
	for i := range y.Data {
		y.Data[i] = value.Data[0]
	}
	return y
}
