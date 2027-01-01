package model

import "slices"

func squeeze[T scalar](x tensor[T], dims IntTensor) tensor[T] {
	if dims.Data == nil {
		return tensor[T]{slices.DeleteFunc(slices.Clone(x.Shape), func(d int) bool { return d == 1 }), x.Data}
	}
	require(len(dims.Shape) == 1, "Squeeze axes")
	s := slices.Clone(x.Shape)
	for _, d := range dims.Data {
		j := axis(d, len(s))
		require(s[j] == 1, "cannot squeeze")
		s[j] = 0
	}
	return tensor[T]{slices.DeleteFunc(s, func(d int) bool { return d == 0 }), x.Data}
}
