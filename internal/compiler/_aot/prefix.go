package model

func prefixSlice(pool *workspace, x, starts, ends, axes, steps IntTensor) IntTensor {
	if len(x.Shape) == 1 && x.Shape[0] == 1 {
		return IntTensor{Shape: []int{0}}
	}
	return slice(pool, x, starts, ends, axes, steps)
}

func prefixCumSum(x, axis IntTensor) IntTensor {
	if len(x.Shape) == 1 && x.Shape[0] == 0 {
		return x
	}
	return cumSum(x, axis)
}

func prefixConcat(pool *workspace, dim int64, zero, sums IntTensor) IntTensor {
	if len(sums.Shape) == 1 && sums.Shape[0] == 0 {
		return output(zero)
	}
	return concat(pool, dim, zero, sums)
}
