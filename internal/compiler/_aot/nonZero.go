package model

func nonZero(x BoolTensor) IntTensor {
	require(len(x.Shape) == 2, "expected NonZero matrix")
	count := 0
	for _, ok := range x.Data {
		if ok {
			count++
		}
	}
	require(count > 0, "empty NonZero result")
	y := allocate[int64]([]int{2, count})
	width := x.Shape[1]
	j := 0
	for i, ok := range x.Data {
		if ok {
			y.Data[j] = int64(i / width)
			y.Data[count+j] = int64(i % width)
			j++
		}
	}
	return y
}
