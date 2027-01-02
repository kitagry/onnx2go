//go:build goexperiment.simd && arm64

package model

import (
	"math"
	"simd/archsimd"
)

func erfBlocks(x, y []float32) int {
	v := archsimd.BroadcastFloat32x4
	limit, split, zero, one := v(3.925), v(.921875), v(0), v(1)
	p0, p1, p2 := v(-5.99104969e-4), v(4.99339588e-3), v(-2.67667342e-2)
	p3, p4, p5 := v(1.12818025e-1), v(-3.76124859e-1), v(1.28379151e-1)
	b0, b1, b2, b3 := v(1.72948930e-5), v(-3.83208680e-4), v(3.88393435e-3), v(-2.42545605e-2)
	b4, b5, b6 := v(1.06777847e-1), v(6.34846687e-1), v(1.28717512e-1)
	log2e, shift, bias := v(math.Log2E), v(12582912), v(127)
	hi, lo := v(-.693145752), v(-1.42860677e-6)
	e0, e1, e2, e3, e4 := v(1.38319808e-3), v(8.37550033e-3), v(4.16689515e-2), v(1.66664466e-1), v(0x1.fffff6p-2)

	i := 0
	for ; i+4 <= len(x); i += 4 {
		z := archsimd.LoadFloat32x4(x[i:])
		a := z.Abs().Min(limit)
		s := a.Mul(a)
		p := s.MulAdd(p0, p1)
		p = s.MulAdd(p, p2)
		p = s.MulAdd(p, p3)
		p = s.MulAdd(p, p4)
		p = s.MulAdd(p, p5)
		p = a.MulAdd(p, a)
		b := a.MulAdd(b0, b1)
		b = a.MulAdd(b, b2)
		b = a.MulAdd(b, b3)
		b = a.MulAdd(b, b4)
		b = a.MulAdd(b, b5)
		b = a.MulAdd(b, b6)
		b = a.MulAdd(b, a).Neg()
		n := b.MulAdd(log2e, shift).Sub(shift)
		r := n.MulAdd(hi, b)
		r = n.MulAdd(lo, r)
		e := r.MulAdd(e0, e1)
		e = r.MulAdd(e, e2)
		e = r.MulAdd(e, e3)
		e = r.MulAdd(e, e4)
		e = r.MulAdd(e, one)
		e = r.MulAdd(e, one).Mul(n.Add(bias).ConvertToUint32().ShiftAllLeft(23).BitsToFloat32())
		p = p.IfElse(a.LessEqual(split), one.Sub(e))
		p.Neg().IfElse(z.Less(zero), p).Store(y[i:])
	}
	return i
}
