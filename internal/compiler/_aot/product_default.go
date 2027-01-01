//go:build !goexperiment.simd || !amd64.v4

package model

func pack(Tensor)                                          {}
func packedProduct(x, w Tensor, pool ...*workspace) Tensor { return matMul(x, w, pool...) }
