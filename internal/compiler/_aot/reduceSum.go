package model

import (
	"math"
	"slices"
)

func reduceSum(x, axes IntTensor, keep bool) IntTensor {
	require(len(x.Shape) > 0, "cannot ReduceSum a scalar")
	require(len(axes.Shape) == 1 && axes.Shape[0] == 1 && len(axes.Data) == 1, "invalid ReduceSum axes")
	last := len(x.Shape) - 1
	require(axes.Data[0] == -1 || axes.Data[0] == int64(last), "expected last axis for ReduceSum")
	shape := slices.Clone(x.Shape)
	n := shape[last]
	if keep {
		shape[last] = 1
	} else {
		shape = shape[:last]
	}
	y := allocate[int64](shape)
	for i := range y.Data {
		var sum int64
		for _, v := range x.Data[i*n:][:n] {
			require((v <= 0 || sum <= math.MaxInt64-v) && (v >= 0 || sum >= math.MinInt64-v), "ReduceSum overflow")
			sum += v
		}
		y.Data[i] = sum
	}
	return y
}
