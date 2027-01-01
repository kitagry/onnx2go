package model

import (
	"fmt"
	"math"
)

func matMul(a, b Tensor) (Tensor, error) {
	m, k, n := a.Shape[0], a.Shape[1], b.Shape[1]
	if k != b.Shape[0] || m > min(math.MaxInt/4, 1<<30)/n {
		return Tensor{}, fmt.Errorf("invalid MatMul shape")
	}
	y := make([]float32, m*n)
	for i := range m {
		for j := range k {
			for l := range n {
				y[i*n+l] += a.Data[i*k+j] * b.Data[j*n+l]
			}
		}
	}
	return Tensor{[]int{m, n}, y}, nil
}
