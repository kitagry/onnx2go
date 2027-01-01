package model

func reshape[T scalar](x tensor[T], dims IntTensor) tensor[T] {
	require(len(dims.Shape) == 1, "Reshape rank")
	s := make([]int, len(dims.Data))
	infer := -1
	for i, d := range dims.Data {
		switch d {
		case -1:
			require(infer < 0, "multiple inferred sizes")
			infer = i
			s[i] = 1
		case 0:
			require(i < len(x.Shape), "invalid copied dimension")
			s[i] = x.Shape[i]
		default:
			require(d > 0 && d <= 1<<30, "invalid size")
			s[i] = int(d)
		}
	}
	if infer >= 0 {
		s[infer] = len(x.Data) / size(s)
	}
	require(size(s) == len(x.Data), "Reshape size")
	return tensor[T]{s, x.Data}
}
