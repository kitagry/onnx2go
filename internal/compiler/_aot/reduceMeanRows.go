package model

func reduceMeanRows(x Tensor, pool ...*workspace) Tensor {
	if len(x.Shape) == 1 {
		return reduceMean(x, IntTensor{Shape: []int{1}, Data: []int64{0}}, false, false, pool...)
	}
	require(len(x.Shape) == 2 && x.Shape[0] > 0, "expected nonempty ReduceMean matrix")
	rows, width := x.Shape[0], x.Shape[1]
	y := allocate[float32]([]int{width}, pool...)
	for j := range width {
		var sum float32
		for i := range rows {
			sum += x.Data[i*width+j]
		}
		y.Data[j] = sum / float32(rows)
	}
	return y
}
