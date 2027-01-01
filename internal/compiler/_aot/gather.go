package model

import "slices"

func gather[T scalar](x tensor[T], ids IntTensor) tensor[T] {
	require(len(x.Shape) > 0, "Gather rank")
	y := allocate[T](slices.Concat(ids.Shape, x.Shape[1:]))
	width := size(x.Shape[1:])
	for i, id := range ids.Data {
		if id < 0 {
			id += int64(x.Shape[0])
		}
		require(id >= 0 && id < int64(x.Shape[0]), "Gather index")
		copy(y.Data[i*width:], x.Data[int(id)*width:][:width])
	}
	return y
}
