package model

import "math"

func matMul(a, b Tensor, pool ...*workspace) Tensor {
	ar, br := len(a.Shape), len(b.Shape)
	require(ar >= 2 && br >= 2, "MatMul rank")
	m, k, n := a.Shape[ar-2], a.Shape[ar-1], b.Shape[br-1]
	require(k == b.Shape[br-2], "MatMul shape")
	batch := broadcast(a.Shape[:ar-2], b.Shape[:br-2])
	y := allocate[float32](append(batch, m, n), pool...)
	clear(y.Data)
	var buf rowBuffer
	partial := buf.partial(m, n)
	for h := range size(batch) {
		l := a.Data[offset(h, batch, a.Shape[:ar-2])*m*k:]
		r := b.Data[offset(h, batch, b.Shape[:br-2])*k*n:]
		out := y.Data[h*m*n:]
		for i := 0; i < m; {
			rows := 1
			if len(partial) > n && i+4 <= m {
				rows = 4
			}
			block := partial[:rows*n]
			for start := 0; start < k; start += 256 {
				rowProduct(l[i*k+start:], r[start*n:], block, k, n, min(k-start, 256))
				for col, v := range block {
					out[i*n+col] += v
				}
				clear(block)
			}
			for row := i; row < i+rows; row++ {
				for col, v := range out[row*n:][:n] {
					if math.Float32bits(v)&0x7f800000 != 0x7f800000 {
						continue
					}
					var sum float64
					for j := range k {
						sum += float64(l[row*k+j]) * float64(r[j*n+col])
					}
					out[row*n+col] = float32(sum)
				}
			}
			i += rows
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
