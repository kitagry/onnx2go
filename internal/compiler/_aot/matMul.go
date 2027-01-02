package model

import "math"

func matMul(a, b Tensor, pool ...*workspace) Tensor {
	if y, ok := tiledMatMul(a, b, pool...); ok {
		return y
	}
	ar, br := len(a.Shape), len(b.Shape)
	require(ar >= 2 && br >= 2, "MatMul rank")
	m, k, n := a.Shape[ar-2], a.Shape[ar-1], b.Shape[br-1]
	require(k == b.Shape[br-2], "MatMul shape")
	batch := broadcast(a.Shape[:ar-2], b.Shape[:br-2])
	y := allocate[float32](append(batch, m, n), pool...)
	clear(y.Data)
	partial := make([]float32, n)
	for h := range size(batch) {
		l := a.Data[offset(h, batch, a.Shape[:ar-2])*m*k:]
		r := b.Data[offset(h, batch, b.Shape[:br-2])*k*n:]
		out := y.Data[h*m*n:]
		for i := range m {
			for start := 0; start < k; start += 256 {
				rowProduct(l[i*k+start:i*k+min(k, start+256)], r[start*n:], partial)
				for col, v := range partial {
					out[i*n+col] += v
				}
				clear(partial)
			}
			for col, v := range out[i*n:][:n] {
				if math.Float32bits(v)&0x7f800000 != 0x7f800000 {
					continue
				}
				var sum float64
				for j := range k {
					sum += float64(l[i*k+j]) * float64(r[j*n+col])
				}
				out[i*n+col] = float32(sum)
			}
		}
	}
	return y
}

func scalarRow(a, b, p []float32) {
	for i, x := range a {
		for j, v := range p {
			p[j] = float32(math.FMA(float64(x), float64(b[i*len(p)+j]), float64(v)))
		}
	}
}
