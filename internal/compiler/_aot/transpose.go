package model

func transpose[T scalar](x tensor[T], perm []int64, pool ...*workspace) tensor[T] {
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
	y := allocate[T](s, pool...)
	outer := transposeAxes(perm)
	n := size(s[outer:])
	pos := make([]int, outer)
	src := 0
	for i := 0; i < len(y.Data); i += n {
		if n == 1 {
			y.Data[i] = x.Data[src]
		} else {
			copy(y.Data[i:i+n], x.Data[src:src+n])
		}
		for j := outer - 1; j >= 0; j-- {
			pos[j]++
			src += strides[j]
			if pos[j] < s[j] {
				break
			}
			src -= s[j] * strides[j]
			pos[j] = 0
		}
	}
	return y
}

func transposeAxes(perm []int64) int {
	outer := len(perm)
	for outer > 0 && int(perm[outer-1]) == outer-1 {
		outer--
	}
	return outer
}
