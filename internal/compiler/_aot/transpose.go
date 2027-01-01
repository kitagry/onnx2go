package model

func transpose[T scalar](x tensor[T], perm []int64) tensor[T] {
	if perm == nil {
		perm = make([]int64, len(x.Shape))
		for i := range perm {
			perm[i] = int64(len(perm) - i - 1)
		}
	}
	require(len(perm) == len(x.Shape), "Transpose rank")
	s := make([]int, len(perm))
	strides := make([]int, len(s))
	source := make([]int, len(s))
	stride := 1
	for j := len(s) - 1; j >= 0; j-- {
		source[j] = stride
		stride *= x.Shape[j]
	}
	seen := make([]bool, len(s))
	for i, d := range perm {
		require(d >= 0 && d < int64(len(s)) && !seen[d], "Transpose permutation")
		seen[d] = true
		s[i] = x.Shape[d]
		strides[i] = source[d]
	}
	y := allocate[T](s)
	for i := range y.Data {
		index, q := 0, i
		for j := len(s) - 1; j >= 0; j-- {
			index += q % s[j] * strides[j]
			q /= s[j]
		}
		y.Data[i] = x.Data[index]
	}
	return y
}
