package compiler

import "math"

func (m matcher) unsqueeze(k string, i int64) string {
	x, d := m.two(k, "Unsqueeze")
	m.ints(d, i)
	return x
}
func (m matcher) sequence(k string, i int64) string {
	v := m.op(k, "Range", 3)
	m.index(v[0], 0)
	m.index(v[2], 1)
	return m.dim(v[1], i)
}
func (m matcher) expand(k string, n int) (string, []string) {
	x, w := m.two(k, "Expand")
	v := m.op(w, "Where", 3)
	shape, minus := m.two(v[0], "Equal")
	same(shape, v[2])
	for i := range n {
		check(m.tensor(minus, 7, int64(n)).integer(i) == -1 && m.tensor(v[1], 7, int64(n)).integer(i) == 1, "invalid expand")
	}
	return x, m.op(shape, "Concat axis=0", n)
}
func (m matcher) mask(k string) bool {
	v := m.op(k, "Where", 3)
	local := m.source[v[0]] != nil && m.source[v[0]].Op == "Unsqueeze"
	if local {
		le := m.unsqueeze(m.unsqueeze(v[0], 0), 0)
		abs, d := m.two(le, "LessOrEqual")
		m.index(d, 64)
		row, col := m.two(m.one(abs, "Abs"), "Sub")
		same(m.one(col, "Transpose perm=[1 0]"), row)
		same(m.sequence(m.unsqueeze(row, 0), 2), v[1])
		m.scalar(v[2], -math.MaxFloat32)
		v = m.op(v[1], "Where", 3)
	}
	same(m.one(v[0], "Cast to=9"), v[2])
	m.scalar(v[1], -math.MaxFloat32)
	one, cast := m.two(v[2], "Sub")
	m.scalar(one, 1)
	mask, shape := m.expand(m.one(cast, "Cast to=1"), 4)
	same(m.unsqueeze(m.unsqueeze(mask, 2), 1), "attention_mask")
	m.ints(shape[1], 1)
	for _, i := range []int{0, 2, 3} {
		same(m.dim(m.unsqueeze(shape[i], 0), int64(min(i, 1))), "attention_mask")
	}
	return local
}
func (m matcher) rotation(k string, query bool) (string, string) {
	direct, rot := m.two(k, "Add")
	x, cos := m.two(direct, "Mul")
	pair, sin := m.two(rot, "Mul")
	raw := x
	axis := "3"
	perm := "Transpose perm=[0 3 1 2]"
	if query {
		raw = m.one(x, "Transpose perm=[0 2 1 3]")
		axis = "-1"
		perm = "Transpose perm=[0 1 3 2]"
	}
	neg, low := m.two(pair, "Concat axis="+axis)
	for i, key := range []string{low, m.one(neg, "Neg")} {
		v := m.op(key, "Slice", 5)
		same(v[0], x)
		m.ints(v[3], 3)
		m.ints(v[4], 1)
		if i == 0 {
			m.ints(v[1], 0)
		} else {
			m.ints(v[2], math.MaxInt64)
		}
		last, two := m.two(m.unsqueeze(v[2-i], 0), "Div")
		m.index(two, 2)
		dims, d := m.two(last, "Gather axis=0")
		m.index(d, 3)
		shape, order := m.two(dims, "Gather axis=0")
		m.ints(order, 0, 2, 1, 3)
		same(m.one(shape, "Shape"), raw)
	}
	angles := m.one(m.unsqueeze(m.one(cos, perm), 1), "Cos")
	same(m.one(m.unsqueeze(m.one(sin, perm), 1), "Sin"), angles)
	a, b := m.two(angles, "Concat axis=1")
	same(a, b)
	expand, cast := m.two(a, "MatMul")
	freq, dims := m.expand(expand, 3)
	row := m.unsqueeze(m.one(cast, "Cast to=1"), 1)
	same(m.sequence(m.unsqueeze(row, 0), 1), "input_ids")
	same(m.dim(m.unsqueeze(dims[0], 0), 0), row)
	m.ints(dims[1], -1)
	m.ints(dims[2], 1)
	return raw, m.weight(freq, 1, 32, 1)
}
func (m matcher) rotaryShape(k, start string, tail ...int64) string {
	x, shape := m.two(k, "Reshape allowzero=0")
	v := m.op(shape, "Concat axis=0", 2+len(tail))
	same(m.dim(m.unsqueeze(v[0], 0), 0), start)
	m.ints(v[1], -1)
	for i, d := range tail {
		m.ints(v[i+2], d)
	}
	return x
}
func (m matcher) rotary(k string, l *Layer, i int) string {
	residual, reduced := m.two(k, "Add")
	act, wo := m.linear(reduced, 1024, 256)
	l.Out = wo
	gelu, right := m.two(act, "Mul")
	a := m.op(m.one(gelu, "FastGelu"), "Slice", 4)
	b := m.op(right, "Slice", 4)
	same(a[0], b[0])
	same(a[2], b[1])
	m.ints(a[1], 0)
	m.ints(a[3], -1)
	m.ints(b[3], -1)
	half, two := m.two(b[2], "Mul")
	same(half, a[2])
	m.ints(two, 2)
	add, two := m.two(half, "Div")
	m.ints(two, 2)
	gather, one := m.two(add, "Add")
	m.ints(one, 1)
	shape, d := m.two(gather, "Gather axis=0")
	m.ints(d, -1)
	same(m.one(shape, "Shape"), a[0])
	norm, wi := m.linear(a[0], 256, 2048)
	l.In = wi
	skip, scale := m.norm(norm)
	same(skip, residual)
	l.Scale = scale
	start, proj := m.two(skip, "Add")
	merge, p := m.linear(proj, 256, 256)
	l.Proj = p
	trans, _ := m.two(merge, "Reshape allowzero=0")
	soft, v := m.two(m.one(trans, "Transpose perm=[0 2 1 3]"), "MatMul")
	dot, mask := m.two(m.one(soft, "Softmax axis=-1"), "Add")
	l.Local = m.mask(mask)
	q, key := m.two(dot, "MatMul")
	query, s := m.two(q, "Mul")
	kt, s2 := m.two(key, "Mul")
	same(s, s2)
	unit, root := m.two(m.one(s, "Sqrt"), "Div")
	check(m.tensor(unit, 1, 1).float(0) == 1, "invalid attention scale")
	slice := m.op(m.one(m.one(root, "Sqrt"), "Cast to=1"), "Slice", 3)
	same(m.one(slice[0], "Shape"), query)
	m.ints(slice[1], -1)
	m.ints(slice[2], math.MaxInt64)
	qr, f := m.rotation(query, true)
	kr, f2 := m.rotation(m.one(kt, "Transpose perm=[0 2 3 1]"), false)
	same(f, f2)
	l.Frequency = f
	var split *Node
	for j, r := range []string{qr, kr, m.one(v, "Transpose perm=[0 2 1 3]")} {
		edge, axis := m.two(r, "Squeeze")
		m.ints(axis, 2)
		n := m.source[edge]
		check(n != nil && signature(n) == "Split axis=2" && len(n.Out) == 3 && n.Out[j] == edge && len(n.In) == 2 && (j == 0 || n == split), "invalid QKV split")
		split = n
	}
	m.ints(split.In[1], 1, 1, 1)
	mat, _ := m.two(split.In[0], "Reshape allowzero=0")
	pre, params := m.linear(mat, 256, 768)
	l.QKV[0] = params
	m.rotaryShape(merge, pre, 256)
	m.rotaryShape(split.In[0], pre, 3, 4, 64)
	if i > 0 {
		var x string
		x, l.Pre = m.norm(pre)
		same(x, start)
	} else {
		same(pre, start)
	}
	return start
}
