package model

import "slices"

func split[T scalar](pool *workspace, x tensor[T], sizes IntTensor, dim int64, count int) []tensor[T] {
	j := axis(dim, len(x.Shape))
	require(len(sizes.Shape) == 1 && len(sizes.Data) == count, "Split count")
	ys := make([]tensor[T], count)
	width := size(x.Shape[j+1:])
	pos := 0
	for i, n := range sizes.Data {
		require(n > 0 && n <= int64(x.Shape[j]-pos), "Split size")
		s := slices.Clone(x.Shape)
		s[j] = int(n)
		ys[i] = allocate[T](s, pool)
		for k := range size(s[:j]) {
			copy(ys[i].Data[k*s[j]*width:], x.Data[(k*x.Shape[j]+pos)*width:][:s[j]*width])
		}
		pos += s[j]
	}
	require(pos == x.Shape[j], "Split total")
	return ys
}
