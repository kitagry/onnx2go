package compiler

import "slices"

func (t *Tensor) int8At(i int) int {
	if len(t.Raw) > 0 {
		return int(int8(t.Raw[i]))
	}
	return int(t.Int32s[i])
}

func (p *Plan) dequantize(n *Node, in []string, version int64) *Tensor {
	check((len(in) == 2 || len(in) == 3) && len(n.Out) == 1, "invalid DequantizeLinear arity")
	x, s := p.Constants[in[0]], p.Constants[in[1]]
	check(x != nil && x.Kind == 3 && s != nil && s.Kind == 1, "expected constant INT8 data and FP32 scale")
	axis := int64(1)
	if len(n.Attr) > 0 {
		a := n.Attr[0]
		check(version >= 13 && len(n.Attr) == 1 && a.Name == "axis" && a.Kind == 2, "invalid DequantizeLinear attributes")
		axis = a.I
	}
	stride, channels := 1, 1
	if len(s.Dims) > 0 {
		rank := int64(len(x.Dims))
		if axis < 0 {
			axis += rank
		}
		check(version >= 13 && len(s.Dims) == 1 && axis >= 0 && axis < rank && s.Dims[0] == x.Dims[axis], "invalid DequantizeLinear scale shape or axis")
		channels = int(s.Dims[0])
		for _, d := range x.Dims[axis+1:] {
			stride *= int(d)
		}
	}
	var zero *Tensor
	if len(in) == 3 {
		zero = p.Constants[in[2]]
		check(zero != nil && zero.Kind == 3 && slices.Equal(zero.Dims, s.Dims), "invalid INT8 zero point")
	}
	for i := range channels {
		check(s.float(i) > 0, "nonpositive scale")
	}
	y := &Tensor{Name: n.Out[0], Dims: x.Dims, Kind: 1, Floats: make([]float32, len(x.Raw)+len(x.Int32s))}
	for i := range y.Floats {
		c := i / stride % channels
		v := x.int8At(i)
		if zero != nil {
			v -= zero.int8At(c)
		}
		y.Floats[i] = float32(v) * s.float(c)
	}
	return y
}
