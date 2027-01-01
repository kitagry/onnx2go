package model

import "slices"

func slice[T scalar](pool *workspace, x tensor[T], starts, ends IntTensor, opts ...IntTensor) tensor[T] {
	require(len(starts.Shape) == 1 && len(starts.Data) == 1 && slices.Equal(starts.Shape, ends.Shape), "expected single Slice axis")
	for _, v := range opts {
		require(slices.Equal(v.Shape, starts.Shape), "Slice parameters")
	}
	j := 0
	if len(opts) > 0 {
		j = axis(opts[0].Data[0], len(x.Shape))
	}
	require(len(opts) < 2 || opts[1].Data[0] == 1, "Slice step")
	require(j < len(x.Shape), "Slice rank")
	bound := func(v int64) int {
		n := int64(x.Shape[j])
		if v < 0 {
			v += n
		}
		return int(min(n, max(0, v)))
	}
	lo, hi := bound(starts.Data[0]), bound(ends.Data[0])
	s := slices.Clone(x.Shape)
	s[j] = hi - lo
	y := allocate[T](s, pool)
	width := size(s[j+1:])
	for i := range size(s[:j]) {
		copy(y.Data[i*s[j]*width:], x.Data[(i*x.Shape[j]+lo)*width:][:s[j]*width])
	}
	return y
}
