//go:build goexperiment.simd && amd64.v4

package model

import (
	"math"
	"simd/archsimd"
)

const panelWidth = 48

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
func tiled(x, w, y []float32, m, k, n int) {
	for col := 0; col < n; col += panelWidth {
		for p := 0; p < k; p += 256 {
			wp := (*[256 * panelWidth]float32)(w[col*k+p*panelWidth:])
			i := 0

			for ; i+5 <= m; i += 5 {
				x0 := (*[256]float32)(x[(i+0)*k+p:])
				var a0_0 archsimd.Float32x16
				var a0_1 archsimd.Float32x16
				var a0_2 archsimd.Float32x16
				x1 := (*[256]float32)(x[(i+1)*k+p:])
				var a1_0 archsimd.Float32x16
				var a1_1 archsimd.Float32x16
				var a1_2 archsimd.Float32x16
				x2 := (*[256]float32)(x[(i+2)*k+p:])
				var a2_0 archsimd.Float32x16
				var a2_1 archsimd.Float32x16
				var a2_2 archsimd.Float32x16
				x3 := (*[256]float32)(x[(i+3)*k+p:])
				var a3_0 archsimd.Float32x16
				var a3_1 archsimd.Float32x16
				var a3_2 archsimd.Float32x16
				x4 := (*[256]float32)(x[(i+4)*k+p:])
				var a4_0 archsimd.Float32x16
				var a4_1 archsimd.Float32x16
				var a4_2 archsimd.Float32x16
				for l := range 256 {
					w0 := archsimd.LoadFloat32x16Array((*[16]float32)(wp[l*panelWidth+0:]))
					w1 := archsimd.LoadFloat32x16Array((*[16]float32)(wp[l*panelWidth+16:]))
					w2 := archsimd.LoadFloat32x16Array((*[16]float32)(wp[l*panelWidth+32:]))
					b0 := archsimd.BroadcastFloat32x16(x0[l])
					a0_0 = b0.MulAdd(w0, a0_0)
					a0_1 = b0.MulAdd(w1, a0_1)
					a0_2 = b0.MulAdd(w2, a0_2)
					b1 := archsimd.BroadcastFloat32x16(x1[l])
					a1_0 = b1.MulAdd(w0, a1_0)
					a1_1 = b1.MulAdd(w1, a1_1)
					a1_2 = b1.MulAdd(w2, a1_2)
					b2 := archsimd.BroadcastFloat32x16(x2[l])
					a2_0 = b2.MulAdd(w0, a2_0)
					a2_1 = b2.MulAdd(w1, a2_1)
					a2_2 = b2.MulAdd(w2, a2_2)
					b3 := archsimd.BroadcastFloat32x16(x3[l])
					a3_0 = b3.MulAdd(w0, a3_0)
					a3_1 = b3.MulAdd(w1, a3_1)
					a3_2 = b3.MulAdd(w2, a3_2)
					b4 := archsimd.BroadcastFloat32x16(x4[l])
					a4_0 = b4.MulAdd(w0, a4_0)
					a4_1 = b4.MulAdd(w1, a4_1)
					a4_2 = b4.MulAdd(w2, a4_2)
				}
				d0_0 := y[(i+0)*n+col+0:]
				a0_0.Add(archsimd.LoadFloat32x16(d0_0)).Store(d0_0)
				d0_1 := y[(i+0)*n+col+16:]
				a0_1.Add(archsimd.LoadFloat32x16(d0_1)).Store(d0_1)
				d0_2 := y[(i+0)*n+col+32:]
				a0_2.Add(archsimd.LoadFloat32x16(d0_2)).Store(d0_2)
				d1_0 := y[(i+1)*n+col+0:]
				a1_0.Add(archsimd.LoadFloat32x16(d1_0)).Store(d1_0)
				d1_1 := y[(i+1)*n+col+16:]
				a1_1.Add(archsimd.LoadFloat32x16(d1_1)).Store(d1_1)
				d1_2 := y[(i+1)*n+col+32:]
				a1_2.Add(archsimd.LoadFloat32x16(d1_2)).Store(d1_2)
				d2_0 := y[(i+2)*n+col+0:]
				a2_0.Add(archsimd.LoadFloat32x16(d2_0)).Store(d2_0)
				d2_1 := y[(i+2)*n+col+16:]
				a2_1.Add(archsimd.LoadFloat32x16(d2_1)).Store(d2_1)
				d2_2 := y[(i+2)*n+col+32:]
				a2_2.Add(archsimd.LoadFloat32x16(d2_2)).Store(d2_2)
				d3_0 := y[(i+3)*n+col+0:]
				a3_0.Add(archsimd.LoadFloat32x16(d3_0)).Store(d3_0)
				d3_1 := y[(i+3)*n+col+16:]
				a3_1.Add(archsimd.LoadFloat32x16(d3_1)).Store(d3_1)
				d3_2 := y[(i+3)*n+col+32:]
				a3_2.Add(archsimd.LoadFloat32x16(d3_2)).Store(d3_2)
				d4_0 := y[(i+4)*n+col+0:]
				a4_0.Add(archsimd.LoadFloat32x16(d4_0)).Store(d4_0)
				d4_1 := y[(i+4)*n+col+16:]
				a4_1.Add(archsimd.LoadFloat32x16(d4_1)).Store(d4_1)
				d4_2 := y[(i+4)*n+col+32:]
				a4_2.Add(archsimd.LoadFloat32x16(d4_2)).Store(d4_2)
			}
			for ; i+1 <= m; i += 1 {
				x0 := (*[256]float32)(x[(i+0)*k+p:])
				var a0_0 archsimd.Float32x16
				var a0_1 archsimd.Float32x16
				var a0_2 archsimd.Float32x16
				for l := range 256 {
					w0 := archsimd.LoadFloat32x16Array((*[16]float32)(wp[l*panelWidth+0:]))
					w1 := archsimd.LoadFloat32x16Array((*[16]float32)(wp[l*panelWidth+16:]))
					w2 := archsimd.LoadFloat32x16Array((*[16]float32)(wp[l*panelWidth+32:]))
					b0 := archsimd.BroadcastFloat32x16(x0[l])
					a0_0 = b0.MulAdd(w0, a0_0)
					a0_1 = b0.MulAdd(w1, a0_1)
					a0_2 = b0.MulAdd(w2, a0_2)
				}
				d0_0 := y[(i+0)*n+col+0:]
				a0_0.Add(archsimd.LoadFloat32x16(d0_0)).Store(d0_0)
				d0_1 := y[(i+0)*n+col+16:]
				a0_1.Add(archsimd.LoadFloat32x16(d0_1)).Store(d0_1)
				d0_2 := y[(i+0)*n+col+32:]
				a0_2.Add(archsimd.LoadFloat32x16(d0_2)).Store(d0_2)
			}
		}
	}
}
func packedProduct(x, w Tensor) Tensor {
	r := len(x.Shape)
	k, n := w.Shape[0], w.Shape[1]
	require(r >= 2 && x.Shape[r-1] == k, "MatMul shape")
	s := append([]int{}, x.Shape...)
	s[r-1] = n
	y := allocate[float32](s)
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
