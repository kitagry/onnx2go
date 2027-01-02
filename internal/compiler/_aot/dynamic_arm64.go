//go:build goexperiment.simd && arm64

package model

import (
	"math"
	"simd/archsimd"
)

func tiledMatMul(a, b Tensor, pool ...*workspace) (Tensor, bool) {
	ar, br := len(a.Shape), len(b.Shape)
	if ar < 2 || br < 2 || a.Shape[ar-1] != b.Shape[br-2] {
		return Tensor{}, false
	}
	m, k, n := a.Shape[ar-2], a.Shape[ar-1], b.Shape[br-1]
	batch := broadcast(a.Shape[:ar-2], b.Shape[:br-2])
	// Smaller products do not repay clearing the buffers.
	if m < 4 || k == 0 || n < 16 || size(append(batch, m, n)) < (1<<16+k-1)/k {
		return Tensor{}, false
	}
	y := allocate[float32](append(batch, m, n), pool...)
	tiledBatches(a, b, y, batch, m, k, n)
	return y, true
}

func tiledBatches(a, b, y Tensor, batch []int, m, k, n int) {
	ar, br := len(a.Shape), len(b.Shape)
	var scratch [4][256 * 16]float32
	var edge [256 * 16]float32
	partial := make([]float32, n)
	for h := range size(batch) {
		l := a.Data[offset(h, batch, a.Shape[:ar-2])*m*k:][:m*k]
		r := b.Data[offset(h, batch, b.Shape[:br-2])*k*n:][:k*n]
		out := y.Data[h*m*n:][:m*n]
		for p := 0; p < k; p += 256 {
			tiledBlock(l, r, out, &scratch, &edge, p, min(256, k-p), m&^3, k, n)
		}
		for i := m &^ 3; i < m; i++ {
			clear(out[i*n:][:n])
			for p := 0; p < k; p += 256 {
				clear(partial)
				rowProduct(l[i*k+p:i*k+min(k, p+256)], r[p*n:], partial)
				for col, v := range partial {
					out[i*n+col] += v
				}
			}
		}
		if finite(Tensor{Data: out}) == nil {
			continue
		}
		for pos, v := range out {
			if math.Float32bits(v)&0x7f800000 != 0x7f800000 {
				continue
			}
			var sum float64
			for j := range k {
				sum += float64(l[pos/n*k+j]) * float64(r[j*n+pos%n])
			}
			out[pos] = float32(sum)
		}
	}
}

func tiledBlock(x, w, y []float32, scratch *[4][256 * 16]float32, edge *[256 * 16]float32, p, depth, m, k, n int) {
	full := n &^ 15
	if full < n {
		for l := range depth {
			copy(edge[l*16:][:16], w[(p+l)*n+full:][:n-full])
		}
	}
	for top := 0; top < m; top += 16 {
		last := min(top+16, m)
		for i := top; i < last; i += 4 {
			spread(&scratch[(i-top)/4], x[i*k+p:], k, depth)
		}
		for col := 0; col < full; col += 16 {
			for i := top; i < last; i += 4 {
				tile(&scratch[(i-top)/4], w[p*n+col:], y[i*n+col:], n, n, depth, p == 0)
			}
		}
		if full == n {
			continue
		}
		for i := top; i < last; i += 4 {
			var z [64]float32
			tile(&scratch[(i-top)/4], edge[:], z[:], 16, 16, depth, true)
			for row := range 4 {
				dst := y[(i+row)*n+full:][:n-full]
				if p == 0 {
					clear(dst)
				}
				for j := range dst {
					dst[j] += z[row*16+j]
				}
			}
		}
	}
}

func tile(wide *[256 * 16]float32, w, y []float32, stride, n, depth int, first bool) {
	var a0_0, a0_1, a0_2, a0_3 archsimd.Float32x4
	var a1_0, a1_1, a1_2, a1_3 archsimd.Float32x4
	var a2_0, a2_1, a2_2, a2_3 archsimd.Float32x4
	var a3_0, a3_1, a3_2, a3_3 archsimd.Float32x4
	for l := range depth {
		row := (*[16]float32)(w[l*stride:])
		lanes := (*[16]float32)(wide[l*16:])
		w0 := archsimd.LoadFloat32x4Array((*[4]float32)(row[0:]))
		w1 := archsimd.LoadFloat32x4Array((*[4]float32)(row[4:]))
		w2 := archsimd.LoadFloat32x4Array((*[4]float32)(row[8:]))
		w3 := archsimd.LoadFloat32x4Array((*[4]float32)(row[12:]))
		b0 := archsimd.LoadFloat32x4Array((*[4]float32)(lanes[0:]))
		a0_0 = b0.MulAdd(w0, a0_0)
		a0_1 = b0.MulAdd(w1, a0_1)
		a0_2 = b0.MulAdd(w2, a0_2)
		a0_3 = b0.MulAdd(w3, a0_3)
		b1 := archsimd.LoadFloat32x4Array((*[4]float32)(lanes[4:]))
		a1_0 = b1.MulAdd(w0, a1_0)
		a1_1 = b1.MulAdd(w1, a1_1)
		a1_2 = b1.MulAdd(w2, a1_2)
		a1_3 = b1.MulAdd(w3, a1_3)
		b2 := archsimd.LoadFloat32x4Array((*[4]float32)(lanes[8:]))
		a2_0 = b2.MulAdd(w0, a2_0)
		a2_1 = b2.MulAdd(w1, a2_1)
		a2_2 = b2.MulAdd(w2, a2_2)
		a2_3 = b2.MulAdd(w3, a2_3)
		b3 := archsimd.LoadFloat32x4Array((*[4]float32)(lanes[12:]))
		a3_0 = b3.MulAdd(w0, a3_0)
		a3_1 = b3.MulAdd(w1, a3_1)
		a3_2 = b3.MulAdd(w2, a3_2)
		a3_3 = b3.MulAdd(w3, a3_3)
	}
	storeTile(y[:], a0_0, a0_1, a0_2, a0_3, first)
	storeTile(y[n:], a1_0, a1_1, a1_2, a1_3, first)
	storeTile(y[2*n:], a2_0, a2_1, a2_2, a2_3, first)
	storeTile(y[3*n:], a3_0, a3_1, a3_2, a3_3, first)
}
