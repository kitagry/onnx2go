package model

import "slices"

func concat[T scalar](pool *workspace, dim int64, xs ...tensor[T]) tensor[T] {
	s := slices.Clone(xs[0].Shape)
	j := axis(dim, len(s))
	s[j] = 0
	for _, x := range xs {
		require(len(x.Shape) == len(s) && slices.Equal(s[:j], x.Shape[:j]) && slices.Equal(s[j+1:], x.Shape[j+1:]), "Concat shape")
		require(x.Shape[j] <= 1<<30-s[j], "Concat size")
		s[j] += x.Shape[j]
	}
	y := allocate[T](s, pool)
	pos := 0
	for i := range size(s[:j]) {
		for _, x := range xs {
			n := size(x.Shape[j:])
			pos += copy(y.Data[pos:], x.Data[i*n:][:n])
		}
	}
	return y
}
