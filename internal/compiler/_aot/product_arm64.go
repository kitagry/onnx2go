//go:build goexperiment.simd && arm64

package model

import (
	"math"
	"simd/archsimd"
)

const panelWidth = 16

func pack(t Tensor) {
	w, k, n := t.Data, t.Shape[0], t.Shape[1]
	z := make([]float32, len(w))
	for col := 0; col < n; col += panelWidth {
		for j := range k {
			copy(z[col*k+j*panelWidth:][:panelWidth], w[j*n+col:])
		}
	}
	copy(w, z)
}

func storeTile(y []float32, a, b, c, d archsimd.Float32x4, first bool) {
	dst := (*[16]float32)(y)
	var z archsimd.Float32x4
	p, q, r, s := z, z, z, z
	if !first {
		p = archsimd.LoadFloat32x4(dst[:4])
		q = archsimd.LoadFloat32x4(dst[4:8])
		r = archsimd.LoadFloat32x4(dst[8:12])
		s = archsimd.LoadFloat32x4(dst[12:])
	}
	p.Add(a).Store(dst[:4])
	q.Add(b).Store(dst[4:8])
	r.Add(c).Store(dst[8:12])
	s.Add(d).Store(dst[12:])
}

func tiled(x, w, y []float32, m, k, n int) {
	for col := 0; col < n; col += panelWidth {
		for p := 0; p < k; p += 256 {
			panel := (*[256 * panelWidth]float32)(w[col*k+p*panelWidth:])
			i := 0
			for ; i+4 <= m; i += 4 {
				x0 := (*[256]float32)(x[i*k+p:])
				var a0_0, a0_1, a0_2, a0_3 archsimd.Float32x4
				x1 := (*[256]float32)(x[(i+1)*k+p:])
				var a1_0, a1_1, a1_2, a1_3 archsimd.Float32x4
				x2 := (*[256]float32)(x[(i+2)*k+p:])
				var a2_0, a2_1, a2_2, a2_3 archsimd.Float32x4
				x3 := (*[256]float32)(x[(i+3)*k+p:])
				var a3_0, a3_1, a3_2, a3_3 archsimd.Float32x4
				for l := range 256 {
					row := (*[16]float32)(panel[l*16:])
					w0 := archsimd.LoadFloat32x4Array((*[4]float32)(row[0:]))
					w1 := archsimd.LoadFloat32x4Array((*[4]float32)(row[4:]))
					w2 := archsimd.LoadFloat32x4Array((*[4]float32)(row[8:]))
					w3 := archsimd.LoadFloat32x4Array((*[4]float32)(row[12:]))
					b0 := archsimd.BroadcastFloat32x4(x0[l])
					a0_0 = b0.MulAdd(w0, a0_0)
					a0_1 = b0.MulAdd(w1, a0_1)
					a0_2 = b0.MulAdd(w2, a0_2)
					a0_3 = b0.MulAdd(w3, a0_3)
					b1 := archsimd.BroadcastFloat32x4(x1[l])
					a1_0 = b1.MulAdd(w0, a1_0)
					a1_1 = b1.MulAdd(w1, a1_1)
					a1_2 = b1.MulAdd(w2, a1_2)
					a1_3 = b1.MulAdd(w3, a1_3)
					b2 := archsimd.BroadcastFloat32x4(x2[l])
					a2_0 = b2.MulAdd(w0, a2_0)
					a2_1 = b2.MulAdd(w1, a2_1)
					a2_2 = b2.MulAdd(w2, a2_2)
					a2_3 = b2.MulAdd(w3, a2_3)
					b3 := archsimd.BroadcastFloat32x4(x3[l])
					a3_0 = b3.MulAdd(w0, a3_0)
					a3_1 = b3.MulAdd(w1, a3_1)
					a3_2 = b3.MulAdd(w2, a3_2)
					a3_3 = b3.MulAdd(w3, a3_3)
				}
				storeTile(y[i*n+col:], a0_0, a0_1, a0_2, a0_3, p == 0)
				storeTile(y[(i+1)*n+col:], a1_0, a1_1, a1_2, a1_3, p == 0)
				storeTile(y[(i+2)*n+col:], a2_0, a2_1, a2_2, a2_3, p == 0)
				storeTile(y[(i+3)*n+col:], a3_0, a3_1, a3_2, a3_3, p == 0)
			}
			for ; i < m; i++ {
				x0 := (*[256]float32)(x[i*k+p:])
				var a0_0, a0_1, a0_2, a0_3 archsimd.Float32x4
				for l := range 256 {
					row := (*[16]float32)(panel[l*16:])
					w0 := archsimd.LoadFloat32x4Array((*[4]float32)(row[0:]))
					w1 := archsimd.LoadFloat32x4Array((*[4]float32)(row[4:]))
					w2 := archsimd.LoadFloat32x4Array((*[4]float32)(row[8:]))
					w3 := archsimd.LoadFloat32x4Array((*[4]float32)(row[12:]))
					b0 := archsimd.BroadcastFloat32x4(x0[l])
					a0_0 = b0.MulAdd(w0, a0_0)
					a0_1 = b0.MulAdd(w1, a0_1)
					a0_2 = b0.MulAdd(w2, a0_2)
					a0_3 = b0.MulAdd(w3, a0_3)
				}
				storeTile(y[i*n+col:], a0_0, a0_1, a0_2, a0_3, p == 0)
			}
		}
	}
}

func packedProduct(x, w Tensor, pool ...*workspace) Tensor {
	r := len(x.Shape)
	k, n := w.Shape[0], w.Shape[1]
	require(r >= 2 && x.Shape[r-1] == k, "MatMul shape")
	s := append([]int{}, x.Shape...)
	s[r-1] = n
	y := allocate[float32](s, pool...)
	tiled(x.Data, w.Data, y.Data, len(x.Data)/k, k, n)
	for pos, v := range y.Data {
		if math.Float32bits(v)&0x7f800000 != 0x7f800000 {
			continue
		}
		row, col := pos/n, pos%n
		base := (col/panelWidth)*panelWidth*k + col%panelWidth
		var sum float64
		for j := range k {
			sum += float64(x.Data[row*k+j]) * float64(w.Data[base+j*panelWidth])
		}
		y.Data[pos] = float32(sum)
	}
	return y
}
