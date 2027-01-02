package model

import "slices"

func reduceMean(x Tensor, axes IntTensor, keep, noop bool, pool ...*workspace) Tensor {
	require(len(axes.Shape) == 1 && axes.Shape[0] == len(axes.Data), "invalid ReduceMean axes")
	shape := slices.Clone(x.Shape)
	n := len(x.Data)
	if len(axes.Data) == 0 {
		if noop {
			y := allocate[float32](shape, pool...)
			copy(y.Data, x.Data)
			return y
		}
		if keep {
			for i := range shape {
				shape[i] = 1
			}
		} else {
			shape = nil
		}
	} else {
		last := len(shape) - 1
		require(len(axes.Data) == 1 && axis(axes.Data[0], len(shape)) == last, "expected last axis for ReduceMean")
		n = shape[last]
		if keep {
			shape[last] = 1
		} else {
			shape = shape[:last]
		}
	}
	y := allocate[float32](shape, pool...)
	for i := range y.Data {
		var sum float64
		for _, v := range x.Data[i*n:][:n] {
			sum += float64(v)
		}
		y.Data[i] = float32(sum / float64(n))
	}
	return y
}
