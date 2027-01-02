package model

import (
	"math"
	"slices"
)

func layerNormalization(x, scale, bias Tensor, dim int64, epsilon float32, pool ...*workspace) Tensor {
	require(dim == -1 || dim == int64(len(x.Shape)-1), "expected last axis")
	require(len(x.Shape) > 0, "LayerNormalization rank")
	n := x.Shape[len(x.Shape)-1]
	require(slices.Equal(broadcast(scale.Shape, x.Shape), x.Shape) && (bias.Data == nil || slices.Equal(broadcast(bias.Shape, x.Shape), x.Shape)), "LayerNormalization parameters")
	param := func(t Tensor, index int) float32 {
		if len(t.Shape) == 1 && len(t.Data) == n {
			return t.Data[index%n]
		}
		return t.Data[offset(index, x.Shape, t.Shape)]
	}
	y := allocate[float32](x.Shape, pool...)
	vectors := len(scale.Shape) == 1 && len(scale.Data) == n && (bias.Data == nil || len(bias.Shape) == 1 && len(bias.Data) == n)
	for i := 0; i < len(x.Data); i += n {
		row := x.Data[i:][:n]
		if vectors && orderedNormalize(row, scale.Data, bias.Data, y.Data[i:i+n], epsilon) {
			continue
		}
		var sum float64
		for _, v := range row {
			sum += float64(v)
		}
		mean := float32(sum / float64(n))
		squares, start := squaredDeviations(row, mean)
		for j := start; j < n; j++ {
			d := float64(row[j] - mean)
			squares[j%8] = float32(math.FMA(d, d, float64(squares[j%8])))
		}
		for step := 4; step > 0; step /= 2 {
			for j := range step {
				squares[j] += squares[j+step]
			}
		}
		variance := squares[0]/float32(n) + epsilon
		if n > 4096 || math.IsInf(float64(variance), 0) {
			avg := float64(mean)
			var sq float64
			for _, v := range row {
				d := float64(v) - avg
				sq += d * d
			}
			inv := 1 / math.Sqrt(sq/float64(n)+float64(epsilon))
			for j, v := range row {
				y.Data[i+j] = float32((float64(v)-avg)*inv) * param(scale, i+j)
				if bias.Data != nil {
					y.Data[i+j] += param(bias, i+j)
				}
			}
			continue
		}
		inv := 1 / float32(math.Sqrt(float64(variance)))
		start = 0
		if vectors {
			start = normalizeBlocks(row, scale.Data, bias.Data, y.Data[i:i+n], mean, inv)
		}
		for j := start; j < n; j++ {
			y.Data[i+j] = (row[j] - mean) * inv * param(scale, i+j)
			if bias.Data != nil {
				y.Data[i+j] += param(bias, i+j)
			}
		}
	}
	return y
}
