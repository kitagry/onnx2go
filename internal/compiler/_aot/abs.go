package model

func abs(a tensor[int64]) tensor[int64] {
	y := allocate[int64](a.Shape)
	for i, x := range a.Data {
		y.Data[i] = max(x, -x)
	}
	return y
}
