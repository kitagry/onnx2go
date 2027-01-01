//go:build goexperiment.simd && amd64.v4

package model

import (
	"math"
	"simd/archsimd"
)

func erfBlocks(x, y []float32) int {
	v := archsimd.BroadcastFloat32x16

	i := 0
	for ; i+16 <= len(x); i += 16 {
		z := archsimd.LoadFloat32x16(x[i:])
		a := z.Abs().Min(v(3.925))
		s := a.Mul(a)
		p := s.MulAdd(v(-5.99104969e-4), v(4.99339588e-3))
		p = s.MulAdd(p, v(-2.67667342e-2))
		p = s.MulAdd(p, v(1.12818025e-1))
		p = s.MulAdd(p, v(-3.76124859e-1))
		p = s.MulAdd(p, v(1.28379151e-1))
		p = a.MulAdd(p, a)
		b := a.MulAdd(v(1.72948930e-5), v(-3.83208680e-4))
		b = a.MulAdd(b, v(3.88393435e-3))
		b = a.MulAdd(b, v(-2.42545605e-2))
		b = a.MulAdd(b, v(1.06777847e-1))
		b = a.MulAdd(b, v(6.34846687e-1))
		b = a.MulAdd(b, v(1.28717512e-1))
		b = a.MulAdd(b, a).Neg()
		n := b.MulAdd(v(math.Log2E), v(12582912)).Sub(v(12582912))
		r := n.MulAdd(v(-.693145752), b)
		r = n.MulAdd(v(-1.42860677e-6), r)
		e := r.MulAdd(v(1.38319808e-3), v(8.37550033e-3))
		e = r.MulAdd(e, v(4.16689515e-2))
		e = r.MulAdd(e, v(1.66664466e-1))
		e = r.MulAdd(e, v(0x1.fffff6p-2))
		e = r.MulAdd(e, v(1))
		e = r.MulAdd(e, v(1)).Mul(n.Add(v(127)).ConvertToUint32().ShiftAllLeft(23).AsFloat32x16())
		p = p.IfElse(a.LessEqual(v(.921875)), v(1).Sub(e))
		p.Neg().IfElse(z.Less(v(0)), p).Store(y[i:])
	}
	return i
}
