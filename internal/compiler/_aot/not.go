package model

func not(a tensor[bool]) tensor[bool] {
	y := allocate[bool](a.Shape)
	for i, x := range a.Data {
		y.Data[i] = !x
	}
	return y
}
