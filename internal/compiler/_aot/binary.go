package model

func commonRun(a, b []int) int {
	n := 1
	for i := 1; i <= min(len(a), len(b)); i++ {
		d := a[len(a)-i]
		if d != b[len(b)-i] {
			break
		}
		n *= d
	}
	return n
}

func binaryOp[T, U scalar](a, b tensor[T], fn func(T, T) U, pool ...*workspace) tensor[U] {
	y := allocate[U](broadcast(a.Shape, b.Shape), pool...)
	switch {
	case len(a.Data) == len(y.Data) && len(b.Data) == len(y.Data):
		for i, x := range a.Data {
			y.Data[i] = fn(x, b.Data[i])
		}
	case len(a.Data) == 1:
		for i, x := range b.Data {
			y.Data[i] = fn(a.Data[0], x)
		}
	case len(b.Data) == 1:
		for i, x := range a.Data {
			y.Data[i] = fn(x, b.Data[0])
		}
	default:
		n := commonRun(a.Shape, b.Shape)
		for start := 0; start < len(y.Data); start += n {
			l := offset(start, y.Shape, a.Shape)
			r := offset(start, y.Shape, b.Shape)
			for j := range n {
				y.Data[start+j] = fn(a.Data[l+j], b.Data[r+j])
			}
		}
	}
	return y
}
