package model

func dimensions(x IntTensor) []int {
	require(len(x.Shape) == 1, "expected shape vector")
	s := make([]int, len(x.Data))
	for i, d := range x.Data {
		require(d > 0 && d <= 1<<30, "invalid size")
		s[i] = int(d)
	}
	return s
}
