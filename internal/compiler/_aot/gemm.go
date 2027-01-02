package model

func gemm(a, b, c Tensor, pool ...*workspace) Tensor {
	require(len(a.Shape) == 2 && len(b.Shape) == 2 && len(c.Shape) == 1, "Gemm rank")
	m, k, n := a.Shape[0], a.Shape[1], b.Shape[0]
	require(k == b.Shape[1] && n == c.Shape[0], "Gemm shape")
	y := allocate[float32]([]int{m, n}, pool...)
	for i := range m {
		row := a.Data[i*k:][:k]
		for j := range n {
			w := b.Data[j*k:][:k]
			var sum float64
			for p, v := range row {
				sum += float64(v) * float64(w[p])
			}
			y.Data[i*n+j] = float32(sum + float64(c.Data[j]))
		}
	}
	return y
}
