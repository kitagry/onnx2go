package model

func neg(a tensor[float32], pool ...*workspace) tensor[float32] {
	y := allocate[float32](a.Shape, pool...)
	for i, x := range a.Data {
		y.Data[i] = -x
	}
	return y
}
