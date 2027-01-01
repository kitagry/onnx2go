package model

func broadcast(a, b []int) []int {
	shape := make([]int, max(len(a), len(b)))
	for i := range shape {
		x, y := 1, 1
		if i < len(a) {
			x = a[len(a)-1-i]
		}
		if i < len(b) {
			y = b[len(b)-1-i]
		}
		require(x == y || x == 1 || y == 1, "incompatible broadcast")
		shape[len(shape)-1-i] = max(x, y)
	}
	return shape
}
func offset(i int, shape, source []int) int {
	idx, stride := 0, 1
	for j := len(source) - 1; j >= 0; j-- {
		d := shape[len(shape)-len(source)+j]
		if source[j] != 1 {
			idx += i % d * stride
		}
		stride *= source[j]
		i /= d
	}
	return idx
}
