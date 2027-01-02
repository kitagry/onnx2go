package model

func gatherND(x, indices IntTensor) IntTensor {
	require(len(x.Shape) == 2, "expected GatherND matrix")
	require(len(indices.Shape) == 2 && indices.Shape[1] == 2, "expected GatherND index pairs")
	index := func(v int64, n int) int {
		if v < 0 {
			v += int64(n)
		}
		require(v >= 0 && v < int64(n), "GatherND index")
		return int(v)
	}
	y := allocate[int64]([]int{indices.Shape[0]})
	for i := range y.Data {
		row := index(indices.Data[2*i], x.Shape[0])
		col := index(indices.Data[2*i+1], x.Shape[1])
		y.Data[i] = x.Data[row*x.Shape[1]+col]
	}
	return y
}
