package model

import "slices"

func loopNonZero(x BoolTensor) IntTensor {
	require(len(x.Shape) == 2, "expected NonZero matrix")
	if !slices.Contains(x.Data, true) {
		return IntTensor{Shape: []int{2, 0}}
	}
	return nonZero(x)
}

func loopTranspose(x IntTensor, perm []int64) IntTensor {
	if slices.Equal(x.Shape, []int{2, 0}) {
		return IntTensor{Shape: []int{0, 2}}
	}
	return transpose(x, perm)
}

func loopGatherND(x, indices IntTensor) IntTensor {
	require(len(x.Shape) == 2, "expected GatherND matrix")
	if slices.Equal(indices.Shape, []int{0, 2}) {
		return IntTensor{Shape: []int{0}}
	}
	return gatherND(x, indices)
}
