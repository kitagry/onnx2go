package model

func relu(a Tensor) (Tensor, error) {
	y := make([]float32, len(a.Data))
	for i, x := range a.Data {
		y[i] = max(x, 0)
	}
	return Tensor{a.Shape, y}, nil
}
