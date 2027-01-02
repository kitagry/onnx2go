package model

func flatten(x Tensor) Tensor {
	require(len(x.Shape) > 0 && size(x.Shape) == len(x.Data), "invalid Flatten shape")
	return Tensor{Shape: []int{x.Shape[0], len(x.Data) / x.Shape[0]}, Data: x.Data}
}
