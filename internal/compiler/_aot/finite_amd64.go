//go:build goexperiment.simd && amd64.v4

package model

import "simd/archsimd"

func finiteBlocks(data []float32) int {
	mask := archsimd.BroadcastUint32x16(0x7f800000)
	i := 0
	for ; i+16 <= len(data); i += 16 {
		x := archsimd.LoadFloat32x16(data[i:])
		if x.AsUint32x16().And(mask).Equal(mask).ToBits() != 0 {
			return -1
		}
	}
	return i
}
