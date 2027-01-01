package model

func divForErf(x, y Tensor, pool ...*workspace) Tensor {
	dst := allocate[float32](x.Shape, pool...)
	factor := 1 / y.Data[0]
	start := scaleErfBlocks(x.Data, dst.Data, factor)
	for i := start; i < len(x.Data); i++ {
		dst.Data[i] = x.Data[i] * factor
	}
	return dst
}
