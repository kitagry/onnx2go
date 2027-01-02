//go:build goexperiment.simd && arm64

package model

import "simd/archsimd"

func rowProduct(a, b, p []float32) {
	n, j := len(p), 0
	for ; j+16 <= n; j += 16 {
		dst := (*[16]float32)(p[j:])
		v0 := archsimd.LoadFloat32x4(dst[:4])
		v1 := archsimd.LoadFloat32x4(dst[4:8])
		v2 := archsimd.LoadFloat32x4(dst[8:12])
		v3 := archsimd.LoadFloat32x4(dst[12:])
		for i, x := range a {
			row := (*[16]float32)(b[i*n+j:])
			s := archsimd.BroadcastFloat32x4(x)
			v0 = s.MulAdd(archsimd.LoadFloat32x4(row[:4]), v0)
			v1 = s.MulAdd(archsimd.LoadFloat32x4(row[4:8]), v1)
			v2 = s.MulAdd(archsimd.LoadFloat32x4(row[8:12]), v2)
			v3 = s.MulAdd(archsimd.LoadFloat32x4(row[12:]), v3)
		}
		v0.Store(dst[:4])
		v1.Store(dst[4:8])
		v2.Store(dst[8:12])
		v3.Store(dst[12:])
	}
	for ; j+4 <= n; j += 4 {
		v := archsimd.LoadFloat32x4(p[j:])
		for i, x := range a {
			v = archsimd.BroadcastFloat32x4(x).MulAdd(archsimd.LoadFloat32x4(b[i*n+j:]), v)
		}
		v.Store(p[j:])
	}
	if j < n {
		v, _ := archsimd.LoadFloat32x4Part(p[j:])
		for i, x := range a {
			row, _ := archsimd.LoadFloat32x4Part(b[i*n+j : (i+1)*n])
			v = archsimd.BroadcastFloat32x4(x).MulAdd(row, v)
		}
		v.StorePart(p[j:])
	}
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

// spread repeats each value of four rows across a vector. Broadcasting inside the tile would compete with its multiplications.
func spread(dst *[256 * 16]float32, x []float32, k, depth int) {
	a, b, c, d := x[:depth], x[k:][:depth], x[2*k:][:depth], x[3*k:][:depth]
	for l := range depth {
		lanes := (*[16]float32)(dst[l*16:])
		archsimd.BroadcastFloat32x4(a[l]).Store(lanes[:4])
		archsimd.BroadcastFloat32x4(b[l]).Store(lanes[4:8])
		archsimd.BroadcastFloat32x4(c[l]).Store(lanes[8:12])
		archsimd.BroadcastFloat32x4(d[l]).Store(lanes[12:])
	}
}
