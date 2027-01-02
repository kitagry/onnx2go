package model

import "math"

// orderedNormalize follows ONNX Runtime's arm64 path, which has no SIMD kernel and uses Welford's method in FP32.
func orderedNormalize(row, scale, bias, dst []float32, epsilon float32) bool {
	if len(row) > 4096 {
		return false
	}
	var mean, squares float32
	for i, v := range row {
		d := v - mean
		mean += float32(d / float32(i+1))
		squares = fused(d, v-mean, squares)
	}
	deviation := float32(math.Sqrt(float64(float32(squares/float32(len(row))) + epsilon)))
	if squares == 0 || !(deviation <= math.MaxFloat32) {
		return false
	}
	scale = scale[:len(row)]
	dst = dst[:len(row)]
	if bias == nil {
		for i, v := range row {
			dst[i] = float32((v-mean)/deviation) * scale[i]
		}
		return true
	}
	bias = bias[:len(row)]
	for i, v := range row {
		dst[i] = fused(float32((v-mean)/deviation), scale[i], bias[i])
	}
	return true
}
