package model

func relu(a tensor[float32]) tensor[float32] {
	y := allocate[float32](a.Shape)
	for i, x := range a.Data {
		y.Data[i] = max(0, x)
	}
	return y
}
