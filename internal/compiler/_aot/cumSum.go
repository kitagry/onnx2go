package model

import (
	"math"
	"slices"
)

func cumSum(x, axis IntTensor) IntTensor {
	require(len(x.Shape) == 1 && x.Shape[0] > 0 && len(axis.Shape) == 0 && len(axis.Data) == 1, "expected CumSum vector and scalar axis")
	require(axis.Data[0] == 0 || axis.Data[0] == -1, "invalid CumSum axis")
	y := allocate[int64](slices.Clone(x.Shape))
	var sum int64
	for i, v := range x.Data {
		require((v <= 0 || sum <= math.MaxInt64-v) && (v >= 0 || sum >= math.MinInt64-v), "CumSum overflow")
		sum += v
		y.Data[i] = sum
	}
	return y
}
