//go:build goexperiment.simd && amd64.v3 && !e5

package main

import "math"

func fastGelu(x vector) vector {
	if x.Abs().LessEqual(splat(math.MaxFloat32)).ToBits() != (1<<lanes)-1 {
		panic("non-finite GELU input")
	}
	u := x.Min(splat(5)).Max(splat(-5))
	t := u.Mul(u.Mul(u).MulAdd(splat(.0356774081), splat(.7978845608)))
	s := t.Mul(t)
	p := s.MulAdd(splat(1), splat(4095))
	p = s.MulAdd(p, splat(2552550))
	p = s.MulAdd(p, splat(523783260))
	p = s.MulAdd(p, splat(41247931725))
	p = s.MulAdd(p, splat(1159525191825))
	p = s.MulAdd(p, splat(7905853580625))
	q := s.MulAdd(splat(91), splat(120120))
	q = s.MulAdd(q, splat(41351310))
	q = s.MulAdd(q, splat(5237832600))
	q = s.MulAdd(q, splat(252070693875))
	q = s.MulAdd(q, splat(3794809718700))
	q = s.MulAdd(q, splat(7905853580625))
	a := t.Mul(p).Div(q)
	y := u.Mul(splat(.5)).Mul(a.Add(splat(1)))
	return y.IfElse(x.Abs().Less(splat(5)), x.Max(splat(0)))
}

func activate(z, out []float32, mul bool) {
	for i := 0; i < len(out); i += 1024 {
		row := z[2*i : 2*i+2048]
		dst := out[i : i+1024]
		for j := 0; j < 1024; j += lanes {
			a := fastGelu(loadVec(row[j:]))
			if mul {
				a = a.Mul(loadVec(row[1024+j:]))
			}
			a.Store(dst[j:])
		}
	}
}
