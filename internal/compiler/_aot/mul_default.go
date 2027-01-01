//go:build !goexperiment.simd || !amd64.v4

package model

func flatProduct[T float32 | int64](x, y tensor[T], pool ...*workspace) (tensor[T], bool) {
	return tensor[T]{}, false
}
