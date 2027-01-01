package model

func divForErf(x, y Tensor, pool ...*workspace) Tensor {
	return binaryOp(x, y, func(a, b float32) float32 { return a * (1 / b) }, pool...)
}
