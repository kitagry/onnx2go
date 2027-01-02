package model

import "slices"

func softmax(x Tensor, dim int64, pool ...*workspace) Tensor {
	require(dim == -1 || dim == int64(len(x.Shape)-1), "expected last axis")
	require(len(x.Shape) > 0, "Softmax rank")
	n := x.Shape[len(x.Shape)-1]
	y := allocate[float32](x.Shape, pool...)
	if n >= 16 && n < 32 && shortSoftmax(x.Data, y.Data, n) {
		return y
	}
	for i := 0; i < len(x.Data); i += n {
		row := x.Data[i:][:n]
		peak := slices.Max(row)
		if orderedSoftmax(row, y.Data[i:i+n], peak) {
			continue
		}
		var a [16]float32
		start := softmaxBlocks(row, y.Data[i:i+n], peak, &a)
		for j := start; j < n; j++ {
			v := row[j]
			e := exponential(v-peak, [4]float32{0x1.694p-10, 0x1.125edcp-7, 0x1.555b5ap-5, 0x1.555450p-3})
			a[j%16] += e
			y.Data[i+j] = e
		}
		total := softmaxSum(&a)
		if n > 256 {
			var sum float64
			for _, v := range y.Data[i:][:n] {
				sum += float64(v)
			}
			total = float32(sum)
		}
		for j := range n {
			y.Data[i+j] *= 1 / total
		}
	}
	return y
}

func softmaxSum(a *[16]float32) float32 {
	for j := range 8 {
		a[j] += a[j+8]
	}
	return ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]))
}
