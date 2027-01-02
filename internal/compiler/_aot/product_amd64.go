//go:build goexperiment.simd && amd64.v4

package model

import (
	"math"
	"simd/archsimd"
)

const panelWidth = 48
const widePanelWidth = 64

func packedWidth(k, n int) int {
	if k%256 == 0 && n%panelWidth == 0 && n%widePanelWidth == 0 {
		return widePanelWidth
	}
	return panelWidth
}

func pack(t Tensor) {
	w, k, n := t.Data, t.Shape[0], t.Shape[1]
	width := packedWidth(k, n)
	z := make([]float32, len(w))
	for col := 0; col < n; col += width {
		for j := range k {
			copy(z[col*k+j*width:][:width], w[j*n+col:])
		}
	}
	copy(w, z)
}

func storeBlock(dst []float32, partial archsimd.Float32x16, first bool) {
	var previous archsimd.Float32x16
	if !first {
		previous = archsimd.LoadFloat32x16(dst)
	}
	partial.Add(previous).Store(dst)
}

func tiled48(x, w, y []float32, m, k, n int) {
	for col := 0; col < n; col += panelWidth {
		for p := 0; p < k; p += 256 {
			wp := (*[256 * panelWidth]float32)(w[col*k+p*panelWidth:])
			i := 0

			for ; i+3 <= m; i += 3 {
				x0 := (*[256]float32)(x[i*k+p:])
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
				for l := range 256 {
					w0 := archsimd.LoadFloat32x16Array((*[16]float32)(wp[l*panelWidth:]))
					w1 := archsimd.LoadFloat32x16Array((*[16]float32)(wp[l*panelWidth+16:]))
					w2 := archsimd.LoadFloat32x16Array((*[16]float32)(wp[l*panelWidth+32:]))
					b0 := archsimd.BroadcastFloat32x16(x0[l])
					a0_0 = w0.MulAdd(b0, a0_0)
					a0_1 = w1.MulAdd(b0, a0_1)
					a0_2 = w2.MulAdd(b0, a0_2)
					b1 := archsimd.BroadcastFloat32x16(x1[l])
					a1_0 = w0.MulAdd(b1, a1_0)
					a1_1 = w1.MulAdd(b1, a1_1)
					a1_2 = w2.MulAdd(b1, a1_2)
					b2 := archsimd.BroadcastFloat32x16(x2[l])
					a2_0 = w0.MulAdd(b2, a2_0)
					a2_1 = w1.MulAdd(b2, a2_1)
					a2_2 = w2.MulAdd(b2, a2_2)
				}
				storeBlock(y[i*n+col:], a0_0, p == 0)
				storeBlock(y[i*n+col+16:], a0_1, p == 0)
				storeBlock(y[i*n+col+32:], a0_2, p == 0)
				storeBlock(y[(i+1)*n+col:], a1_0, p == 0)
				storeBlock(y[(i+1)*n+col+16:], a1_1, p == 0)
				storeBlock(y[(i+1)*n+col+32:], a1_2, p == 0)
				storeBlock(y[(i+2)*n+col:], a2_0, p == 0)
				storeBlock(y[(i+2)*n+col+16:], a2_1, p == 0)
				storeBlock(y[(i+2)*n+col+32:], a2_2, p == 0)
			}
			for ; i < m; i++ {
				x0 := (*[256]float32)(x[i*k+p:])
				var a0_0 archsimd.Float32x16
				var a0_1 archsimd.Float32x16
				var a0_2 archsimd.Float32x16
				for l := range 256 {
					w0 := archsimd.LoadFloat32x16Array((*[16]float32)(wp[l*panelWidth:]))
					w1 := archsimd.LoadFloat32x16Array((*[16]float32)(wp[l*panelWidth+16:]))
					w2 := archsimd.LoadFloat32x16Array((*[16]float32)(wp[l*panelWidth+32:]))
					b0 := archsimd.BroadcastFloat32x16(x0[l])
					a0_0 = w0.MulAdd(b0, a0_0)
					a0_1 = w1.MulAdd(b0, a0_1)
					a0_2 = w2.MulAdd(b0, a0_2)
				}
				storeBlock(y[i*n+col:], a0_0, p == 0)
				storeBlock(y[i*n+col+16:], a0_1, p == 0)
				storeBlock(y[i*n+col+32:], a0_2, p == 0)
			}
		}
	}
}

func tiled(x, w, y []float32, m, k, n int) {
	if packedWidth(k, n) == widePanelWidth {
		tiled64(x, w, y, m, k, n)
		return
	}
	tiled48(x, w, y, m, k, n)
}

func tiled64(x, w, y []float32, m, k, n int) {
	const width = widePanelWidth
	for col := 0; col < n; col += width {
		for p := 0; p < k; p += 256 {
			wp := (*[256 * width]float32)(w[col*k+p*width:])
			i := 0
			for ; i+3 <= m; i += 3 {
				x0 := (*[256]float32)(x[i*k+p:])
				var a0_0, a0_1, a0_2, a0_3 archsimd.Float32x16
				x1 := (*[256]float32)(x[(i+1)*k+p:])
				var a1_0, a1_1, a1_2, a1_3 archsimd.Float32x16
				x2 := (*[256]float32)(x[(i+2)*k+p:])
				var a2_0, a2_1, a2_2, a2_3 archsimd.Float32x16
				wptr0 := wp
				wptr1 := (*[256*width - 16]float32)(wp[16:])
				wptr2 := (*[256*width - 32]float32)(wp[32:])
				wptr3 := (*[256*width - 48]float32)(wp[48:])
				for l := range 256 {
					b0 := archsimd.BroadcastFloat32x16(x0[l])
					b1 := archsimd.BroadcastFloat32x16(x1[l])
					b2 := archsimd.BroadcastFloat32x16(x2[l])
					w0 := archsimd.LoadFloat32x16Array((*[16]float32)(wptr0[l*width:]))
					a0_0 = b0.MulAdd(w0, a0_0)
					a1_0 = b1.MulAdd(w0, a1_0)
					a2_0 = b2.MulAdd(w0, a2_0)
					w1 := archsimd.LoadFloat32x16Array((*[16]float32)(wptr1[l*width:]))
					a0_1 = b0.MulAdd(w1, a0_1)
					a1_1 = b1.MulAdd(w1, a1_1)
					a2_1 = b2.MulAdd(w1, a2_1)
					w2 := archsimd.LoadFloat32x16Array((*[16]float32)(wptr2[l*width:]))
					a0_2 = b0.MulAdd(w2, a0_2)
					a1_2 = b1.MulAdd(w2, a1_2)
					a2_2 = b2.MulAdd(w2, a2_2)
					w3 := archsimd.LoadFloat32x16Array((*[16]float32)(wptr3[l*width:]))
					a0_3 = b0.MulAdd(w3, a0_3)
					a1_3 = b1.MulAdd(w3, a1_3)
					a2_3 = b2.MulAdd(w3, a2_3)
				}
				storeBlock(y[i*n+col:], a0_0, p == 0)
				storeBlock(y[i*n+col+16:], a0_1, p == 0)
				storeBlock(y[i*n+col+32:], a0_2, p == 0)
				storeBlock(y[i*n+col+48:], a0_3, p == 0)
				storeBlock(y[(i+1)*n+col:], a1_0, p == 0)
				storeBlock(y[(i+1)*n+col+16:], a1_1, p == 0)
				storeBlock(y[(i+1)*n+col+32:], a1_2, p == 0)
				storeBlock(y[(i+1)*n+col+48:], a1_3, p == 0)
				storeBlock(y[(i+2)*n+col:], a2_0, p == 0)
				storeBlock(y[(i+2)*n+col+16:], a2_1, p == 0)
				storeBlock(y[(i+2)*n+col+32:], a2_2, p == 0)
				storeBlock(y[(i+2)*n+col+48:], a2_3, p == 0)
			}
			if i+2 <= m {
				x0 := (*[256]float32)(x[i*k+p:])
				var a0_0, a0_1, a0_2, a0_3 archsimd.Float32x16
				x1 := (*[256]float32)(x[(i+1)*k+p:])
				var a1_0, a1_1, a1_2, a1_3 archsimd.Float32x16
				wptr0 := wp
				wptr1 := (*[256*width - 16]float32)(wp[16:])
				wptr2 := (*[256*width - 32]float32)(wp[32:])
				wptr3 := (*[256*width - 48]float32)(wp[48:])
				for l := range 256 {
					b0 := archsimd.BroadcastFloat32x16(x0[l])
					b1 := archsimd.BroadcastFloat32x16(x1[l])
					w0 := archsimd.LoadFloat32x16Array((*[16]float32)(wptr0[l*width:]))
					a0_0 = b0.MulAdd(w0, a0_0)
					a1_0 = b1.MulAdd(w0, a1_0)
					w1 := archsimd.LoadFloat32x16Array((*[16]float32)(wptr1[l*width:]))
					a0_1 = b0.MulAdd(w1, a0_1)
					a1_1 = b1.MulAdd(w1, a1_1)
					w2 := archsimd.LoadFloat32x16Array((*[16]float32)(wptr2[l*width:]))
					a0_2 = b0.MulAdd(w2, a0_2)
					a1_2 = b1.MulAdd(w2, a1_2)
					w3 := archsimd.LoadFloat32x16Array((*[16]float32)(wptr3[l*width:]))
					a0_3 = b0.MulAdd(w3, a0_3)
					a1_3 = b1.MulAdd(w3, a1_3)
				}
				storeBlock(y[i*n+col:], a0_0, p == 0)
				storeBlock(y[i*n+col+16:], a0_1, p == 0)
				storeBlock(y[i*n+col+32:], a0_2, p == 0)
				storeBlock(y[i*n+col+48:], a0_3, p == 0)
				storeBlock(y[(i+1)*n+col:], a1_0, p == 0)
				storeBlock(y[(i+1)*n+col+16:], a1_1, p == 0)
				storeBlock(y[(i+1)*n+col+32:], a1_2, p == 0)
				storeBlock(y[(i+1)*n+col+48:], a1_3, p == 0)
				i += 2
			}
			for ; i < m; i++ {
				x0 := (*[256]float32)(x[i*k+p:])
				var a0_0, a0_1, a0_2, a0_3 archsimd.Float32x16
				wptr0 := wp
				wptr1 := (*[256*width - 16]float32)(wp[16:])
				wptr2 := (*[256*width - 32]float32)(wp[32:])
				wptr3 := (*[256*width - 48]float32)(wp[48:])
				for l := range 256 {
					b0 := archsimd.BroadcastFloat32x16(x0[l])
					w0 := archsimd.LoadFloat32x16Array((*[16]float32)(wptr0[l*width:]))
					a0_0 = b0.MulAdd(w0, a0_0)
					w1 := archsimd.LoadFloat32x16Array((*[16]float32)(wptr1[l*width:]))
					a0_1 = b0.MulAdd(w1, a0_1)
					w2 := archsimd.LoadFloat32x16Array((*[16]float32)(wptr2[l*width:]))
					a0_2 = b0.MulAdd(w2, a0_2)
					w3 := archsimd.LoadFloat32x16Array((*[16]float32)(wptr3[l*width:]))
					a0_3 = b0.MulAdd(w3, a0_3)
				}
				storeBlock(y[i*n+col:], a0_0, p == 0)
				storeBlock(y[i*n+col+16:], a0_1, p == 0)
				storeBlock(y[i*n+col+32:], a0_2, p == 0)
				storeBlock(y[i*n+col+48:], a0_3, p == 0)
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
	width := packedWidth(k, n)
	for pos, v := range y.Data {
		if math.Float32bits(v)&0x7f800000 != 0x7f800000 {
			continue
		}
		row, col := pos/n, pos%n
		base := (col/width)*width*k + col%width
		var sum float64
		for j := range k {
			sum += float64(x.Data[row*k+j]) * float64(w.Data[base+j*width])
		}
		y.Data[pos] = float32(sum)
	}
	return y
}
