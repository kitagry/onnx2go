package model

func shape[T scalar](x tensor[T]) IntTensor {
	y := allocate[int64]([]int{len(x.Shape)})
	for i, d := range x.Shape {
		y.Data[i] = int64(d)
	}
	return y
}
