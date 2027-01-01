package model

func erf(x Tensor, pool ...*workspace) Tensor {
	y := allocate[float32](x.Shape, pool...)
	start := erfBlocks(x.Data, y.Data)
	for i := start; i < len(x.Data); i++ {
		z := x.Data[i]
		a := min(max(z, -z), float32(3.925))
		var p float32
		if a <= .921875 {
			s := a * a
			p = fma(s, -5.99104969e-4, 4.99339588e-3)
			p = fma(s, p, -2.67667342e-2)
			p = fma(s, p, 1.12818025e-1)
			p = fma(s, p, -3.76124859e-1)
			p = fma(s, p, 1.28379151e-1)
			p = fma(a, p, a)
		} else {
			b := fma(a, 1.72948930e-5, -3.83208680e-4)
			b = fma(a, b, 3.88393435e-3)
			b = fma(a, b, -2.42545605e-2)
			b = fma(a, b, 1.06777847e-1)
			b = fma(a, b, 6.34846687e-1)
			b = fma(a, b, 1.28717512e-1)
			b = fma(a, b, a)
			p = 1 - exponential(-b, [4]float32{1.38319808e-3, 8.37550033e-3, 4.16689515e-2, 1.66664466e-1})
		}
		if z < 0 {
			p = -p
		}
		y.Data[i] = p
	}
	return y
}
