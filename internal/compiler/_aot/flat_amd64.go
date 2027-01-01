//go:build goexperiment.simd && amd64.v4

package model

import "simd/archsimd"

func flatBinary[T float32 | int64](x, y tensor[T], op func(archsimd.Float32x16, archsimd.Float32x16) archsimd.Float32x16, tail func(float32, float32) float32, pool ...*workspace) (tensor[T], bool) {
	a, ok := any(x.Data).([]float32)
	if !ok {
		return tensor[T]{}, false
	}
	b := any(y.Data).([]float32)
	if len(a) == 1 {
		a, b = b, a
	}
	if len(a) != len(b) && len(b) != 1 {
		return tensor[T]{}, false
	}
	shape := broadcast(x.Shape, y.Shape)
	if size(shape) != len(a) {
		return tensor[T]{}, false
	}
	z := allocate[T](shape, pool...)
	d := any(z.Data).([]float32)
	i := 0
	if len(b) == 1 {
		s := archsimd.BroadcastFloat32x16(b[0])
		for ; i+16 <= len(a); i += 16 {
			op(archsimd.LoadFloat32x16(a[i:]), s).Store(d[i:])
		}
		for ; i < len(a); i++ {
			d[i] = tail(a[i], b[0])
		}
	} else {
		for ; i+16 <= len(a); i += 16 {
			op(archsimd.LoadFloat32x16(a[i:]), archsimd.LoadFloat32x16(b[i:])).Store(d[i:])
		}
		for ; i < len(a); i++ {
			d[i] = tail(a[i], b[i])
		}
	}
	return z, true
}
