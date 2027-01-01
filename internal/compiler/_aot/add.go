package model

import "fmt"

func add(a, b Tensor) (Tensor, error) {
	if len(a.Shape) < len(b.Shape) || len(a.Data) < len(b.Data) {
		a, b = b, a
	}
	if len(a.Shape) != 2 || a.Shape[1] != b.Shape[len(b.Shape)-1] || len(b.Data) != len(a.Data) && len(b.Data) != a.Shape[1] {
		return Tensor{}, fmt.Errorf("invalid Add shape")
	}
	y := make([]float32, len(a.Data))
	for i, x := range a.Data {
		y[i] = x + b.Data[i%len(b.Data)]
	}
	return Tensor{a.Shape, y}, nil
}
