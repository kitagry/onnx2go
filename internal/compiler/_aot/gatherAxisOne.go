package model

import "slices"

func gatherAxisOne[T scalar](x tensor[T], ids IntTensor) tensor[T] {
	require(len(x.Shape) >= 2, "Gather rank")
	y := allocate[T](slices.Concat(x.Shape[:1], ids.Shape, x.Shape[2:]))
	width := size(x.Shape[2:])
	depth := x.Shape[1]
	dst := y.Data
	for row := range x.Shape[0] {
		for _, id := range ids.Data {
			if id < 0 {
				id += int64(depth)
			}
			require(id >= 0 && id < int64(depth), "Gather index")
			start := (row*depth + int(id)) * width
			copy(dst[:width], x.Data[start:start+width])
			dst = dst[width:]
		}
	}
	return y
}
