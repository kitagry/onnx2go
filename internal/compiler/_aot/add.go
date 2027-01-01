package model

func add[T float32 | int64](x, y tensor[T], pool ...*workspace) tensor[T] {
	if z, ok := flatSum(x, y, pool...); ok {
		return z
	}
	if len(x.Shape) == 2 && len(y.Shape) <= 2 || len(y.Shape) == 2 && len(x.Shape) <= 2 {
		s := broadcast(x.Shape, y.Shape)
		contiguous := func(t tensor[T]) bool { return len(t.Data) == 1 || t.Shape[len(t.Shape)-1] == s[1] }
		if contiguous(x) && contiguous(y) {
			z := allocate[T](s, pool...)
			for i := range z.Data {
				z.Data[i] = x.Data[i%len(x.Data)] + y.Data[i%len(y.Data)]
			}
			return z
		}
	}
	return binaryOp(x, y, func(a, b T) T { return a + b }, pool...)
}
