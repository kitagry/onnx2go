//go:build goexperiment.simd && arm64

package model

import "simd/archsimd"

func finiteBlocks(data []float32) int {
	var p, q, r, s archsimd.Uint32x4
	i := 0
	for ; i+16 <= len(data); i += 16 {
		x := (*[16]float32)(data[i:])
		p = p.Max(archsimd.LoadFloat32x4(x[:4]).Abs().ToBits())
		q = q.Max(archsimd.LoadFloat32x4(x[4:8]).Abs().ToBits())
		r = r.Max(archsimd.LoadFloat32x4(x[8:12]).Abs().ToBits())
		s = s.Max(archsimd.LoadFloat32x4(x[12:]).Abs().ToBits())
	}
	if p.Max(q).Max(r.Max(s)).ReduceMax() >= 0x7f800000 {
		return -1
	}
	return i
}
