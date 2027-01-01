//go:build goexperiment.simd && amd64.v4

package model

import "simd/archsimd"

func squaredDeviations(row []float32, mean float32) ([8]float32, int) {
	var sum archsimd.Float32x8
	center := archsimd.BroadcastFloat32x8(mean)
	i := 0
	for ; i+8 <= len(row); i += 8 {
		d := archsimd.LoadFloat32x8(row[i:]).Sub(center).ConvertToFloat64()
		sum = d.MulAdd(d, sum.ConvertToFloat64()).ConvertToFloat32()
	}
	var lanes [8]float32
	sum.StoreArray(&lanes)
	return lanes, i
}

func normalizeBlocks(row, scale, bias, dst []float32, mean, inv float32) int {
	center := archsimd.BroadcastFloat32x16(mean)
	factor := archsimd.BroadcastFloat32x16(inv)
	i := 0
	for ; i+16 <= len(row); i += 16 {
		v := archsimd.LoadFloat32x16(row[i:]).Sub(center).Mul(factor).Mul(archsimd.LoadFloat32x16(scale[i:]))
		if bias != nil {
			v = v.Add(archsimd.LoadFloat32x16(bias[i:]))
		}
		v.Store(dst[i:])
	}
	return i
}
