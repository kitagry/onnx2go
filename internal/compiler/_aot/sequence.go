package model

func sequence(start, end, step IntTensor) IntTensor {
	require(len(start.Shape)+len(end.Shape)+len(step.Shape) == 0 && step.Data[0] == 1, "expected scalar Range with unit step")
	a, b := start.Data[0], end.Data[0]
	require(b > a && b-a > 0 && b-a <= 1<<30, "invalid Range")
	y := allocate[int64]([]int{int(b - a)})
	for i := range y.Data {
		y.Data[i] = a + int64(i)
	}
	return y
}
