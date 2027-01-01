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
	shape := broadcast(x.Shape, y.Shape)
	count := size(shape)
	if len(b) != 1 && (len(a) != len(b) || count != len(a)) {
		run := commonRun(x.Shape, y.Shape)
		if run < 16 {
			return tensor[T]{}, false
		}
		z := allocate[T](shape, pool...)
		d := any(z.Data).([]float32)
		for start := 0; start < count; start += run {
			l := offset(start, shape, x.Shape)
			r := offset(start, shape, y.Shape)
			flatRun(a[l:l+run], b[r:r+run], d[start:start+run], op, tail)
		}
		return z, true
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
		flatRun(a, b, d, op, tail)
	}
	return z, true
}

func flatRun(a, b, d []float32, op func(archsimd.Float32x16, archsimd.Float32x16) archsimd.Float32x16, tail func(float32, float32) float32) {
	i := 0
	for ; i+16 <= len(a); i += 16 {
		op(archsimd.LoadFloat32x16(a[i:]), archsimd.LoadFloat32x16(b[i:])).Store(d[i:])
	}
	for ; i < len(a); i++ {
		d[i] = tail(a[i], b[i])
	}
}
