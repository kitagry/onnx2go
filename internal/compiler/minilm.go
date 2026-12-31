package compiler

import "math"

func (m matcher) miniMask(k string) {
	v := m.op(k, "Where", 3)
	same(m.one(m.one(v[0], "Cast to=9"), "Cast to=9"), v[2])
	m.scalar(v[1], -math.MaxFloat32)
	one, cast := m.two(v[2], "Sub")
	m.scalar(one, 1)
	mask, expanded := m.two(m.one(cast, "Cast to=1"), "Expand")
	same(m.unsqueeze(m.unsqueeze(mask, 2), 1), "attention_mask")
	where := m.op(expanded, "Where", 3)
	shape, negative := m.two(where[0], "Equal")
	same(shape, where[2])
	ones, minus := m.two(negative, "Mul")
	same(ones, where[1])
	m.index(minus, -1)
	n := m.source[ones]
	check(n != nil && n.Op == "ConstantOfShape" && len(n.In) == 1 && len(n.Out) == 1 && len(n.Attr) == 1, "invalid mask expansion")
	a := n.Attr[0]
	check(a.Name == "value" && a.Kind == 4 && a.T != nil && a.T.Kind == 7 && len(a.T.Dims) == 1 && a.T.Dims[0] == 1, "invalid mask fill")
	validateTensor(a.T)
	check(a.T.integer(0) == 1, "invalid mask fill value")
	same(m.one(n.In[0], "Shape"), shape)
	dims, flat := m.two(shape, "Reshape allowzero=0")
	m.ints(flat, -1)
	axes := m.op(dims, "Concat axis=0", 4)
	same(m.dim(m.unsqueeze(axes[0], 0), 0), "attention_mask")
	m.ints(axes[1], 1)
	same(m.dim(m.unsqueeze(axes[2], 0), 1), "input_ids")
	same(m.dim(m.unsqueeze(axes[3], 0), 1), "attention_mask")
}

func (m matcher) miniAttention(soft string) (string, string) {
	dot, mask := m.two(m.one(soft, "Softmax axis=-1"), "Add")
	m.miniMask(mask)
	q, k := m.two(dot, "MatMul")
	query, a := m.two(q, "Mul")
	key, b := m.two(k, "Mul")
	scale := m.one(a, "Sqrt")
	same(m.one(b, "Sqrt"), scale)
	one, root := m.two(m.one(scale, "Cast to=1"), "Div")
	check(m.tensor(one, 1, 1).float(0) == 1, "invalid attention numerator")
	dims := m.op(m.one(m.one(root, "Sqrt"), "Cast to=1"), "Slice", 3)
	same(m.one(dims[0], "Shape"), query)
	m.ints(dims[1], -1)
	m.ints(dims[2], math.MaxInt64)
	return query, key
}
