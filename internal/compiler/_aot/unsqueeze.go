package model

func unsqueeze[T scalar](x tensor[T], dims IntTensor) tensor[T] {
	require(len(dims.Shape) == 1, "Unsqueeze axes")
	s := make([]int, len(x.Shape)+len(dims.Data))
	for _, d := range dims.Data {
		j := axis(d, len(s))
		require(s[j] == 0, "duplicate axis")
		s[j] = 1
	}
	j := 0
	for i, d := range s {
		if d == 0 {
			s[i] = x.Shape[j]
			j++
		}
	}
	return tensor[T]{s, x.Data}
}
