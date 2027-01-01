package compiler

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"
)

func (m matcher) modernNorm(k string) (string, []string) {
	div, w := m.two(k, "Mul")
	sub, root := m.two(div, "Div")
	mean, eps := m.two(m.one(root, "Sqrt"), "Add")
	m.scalar(eps, 1e-5)
	x, power := m.two(m.one(mean, "ReduceMean axes=[-1]"), "Pow")
	same(x, sub)
	m.scalar(power, 2)
	return m.center(sub, "ReduceMean axes=[-1]"), []string{m.weight(w, 768)}
}

func (m matcher) modernGelu(k string) string {
	product, half := m.two(k, "Mul")
	m.scalar(half, .5)
	x, sum := m.two(product, "Mul")
	erf, one := m.two(sum, "Add")
	m.scalar(one, 1)
	y, root := m.two(m.one(erf, "Erf"), "Div")
	same(x, y)
	m.scalar(root, math.Sqrt2)
	return x
}

func (m matcher) modernMask(k string, local bool) {
	v := m.op(k, "Where", 3)
	if local {
		le, axes := m.two(m.one(v[0], "Not"), "Unsqueeze")
		m.ints(axes, 1, 0)
		abs, d := m.two(le, "LessOrEqual")
		m.index(d, 64)
		row, col := m.two(m.one(abs, "Abs"), "Sub")
		same(m.one(col, "Transpose perm=[1 0]"), row)
		same(m.sequence(m.unsqueeze(row, 0), 2), v[2])
		m.scalar(v[1], -math.MaxFloat32)
		v = m.op(v[2], "Where", 3)
	}
	same(m.one(v[0], "Cast to=9"), v[2])
	m.scalar(v[1], -math.MaxFloat32)
	one, cast := m.two(v[2], "Sub")
	m.scalar(one, 1)
	mask, shape := m.expand(m.one(cast, "Cast to=1"), 4)
	src, axes := m.two(mask, "Unsqueeze")
	same(src, "attention_mask")
	m.ints(axes, 1, 2)
	m.ints(shape[1], 1)
	for _, i := range []int{0, 2, 3} {
		same(m.dim(m.unsqueeze(shape[i], 0), int64(min(i, 1))), src)
	}
}

func (m matcher) modernRotation(k string) (string, string) {
	direct, rot := m.two(k, "Add")
	x, cos := m.two(direct, "Mul")
	pair, sin := m.two(rot, "Mul")
	neg, low := m.two(pair, "Concat axis=-1")
	for i, key := range []string{low, m.one(neg, "Neg")} {
		v := m.op(key, "Slice", 5)
		same(v[0], x)
		m.ints(v[1], int64(i*32))
		m.ints(v[2], []int64{32, math.MaxInt64}[i])
		m.ints(v[3], 3)
		m.ints(v[4], 1)
	}
	angles := m.one(m.unsqueeze(cos, 1), "Cos")
	same(m.one(m.unsqueeze(sin, 1), "Sin"), angles)
	a, b := m.two(angles, "Concat axis=-1")
	same(a, b)
	freq, cast := m.two(m.one(a, "Transpose perm=[0 2 1]"), "MatMul")
	row, axes := m.two(m.one(cast, "Cast to=1"), "Unsqueeze")
	m.ints(axes, 0, 1)
	same(m.sequence(row, 1), "input_ids")
	return x, m.weight(freq, 1, 32, 1)
}

func (m matcher) modernLayer(k string, l *Layer, i int) string {
	skip, out := m.two(k, "Add")
	gate, wo := m.linear(out, 1152, 768)
	l.Out = wo
	gelu, right := m.two(gate, "Mul")
	a, b := m.op(m.modernGelu(gelu), "Slice", 4), m.op(right, "Slice", 4)
	same(a[0], b[0])
	m.ints(a[1], 0)
	m.ints(a[2], 1152)
	m.ints(b[1], 1152)
	m.ints(b[2], 2304)
	m.ints(a[3], -1)
	m.ints(b[3], -1)
	norm, wi := m.linear(a[0], 768, 2304)
	l.In = wi
	residual, scale := m.modernNorm(norm)
	same(skip, residual)
	l.Scale = scale
	start, proj := m.two(skip, "Add")
	merge, p := m.linear(proj, 768, 768)
	l.Proj = p
	pre := start
	if i > 0 {
		_, shape := m.two(merge, "Reshape allowzero=0")
		pre = m.dim(m.unsqueeze(m.op(shape, "Concat axis=0", 3)[0], 0), 0)
		x, params := m.modernNorm(pre)
		same(x, start)
		l.Pre = params
	}
	trans := m.rotaryShape(merge, pre, 768)
	soft, v := m.two(m.one(trans, "Transpose perm=[0 2 1 3]"), "MatMul")
	dot, mask := m.two(m.one(soft, "Softmax axis=-1"), "Add")
	l.Local = i%3 != 0
	m.modernMask(mask, l.Local)
	q, key := m.two(dot, "MatMul")
	query, s := m.two(q, "Mul")
	kt, s2 := m.two(key, "Mul")
	for _, d := range []string{s, s2} {
		check(m.tensor(d, 1, 1).float(0) == float32(1/math.Sqrt(8)), "invalid attention scale")
	}
	qr, f := m.modernRotation(query)
	kr, f2 := m.modernRotation(m.one(kt, "Transpose perm=[0 1 3 2]"))
	same(f, f2)
	l.Frequency = f
	var split *Node
	for j, r := range []string{qr, kr, v} {
		edge, axis := m.two(r, "Squeeze")
		m.ints(axis, 2)
		n := m.source[edge]
		check(n != nil && signature(n) == "Split axis=2" && len(n.Out) == 3 && n.Out[j] == edge && len(n.In) == 2 && (j == 0 || n == split), "invalid QKV split")
		split = n
	}
	m.ints(split.In[1], 1, 1, 1)
	mat := m.rotaryShape(m.one(split.In[0], "Transpose perm=[0 3 2 1 4]"), pre, 3, 12, 64)
	input, w := m.linear(mat, 768, 2304)
	same(input, pre)
	l.QKV[0] = w
	return start
}

func (m matcher) modern(dims []string) *Encoder {
	for _, n := range m.Nodes {
		check(n.Domain == "", "unsupported domain %q", n.Domain)
	}
	same(m.Outputs[0], "logits")
	bias, decoder := m.two("logits", "Add")
	head, trans := m.two(decoder, "MatMul")
	embed := m.one(trans, "Transpose")
	gelu, hn := m.modernNorm(head)
	final, w := m.linear(m.modernGelu(gelu), 768, 768)
	k, end := m.modernNorm(final)
	enc := &Encoder{Layers: make([]Layer, 22)}
	for i := len(enc.Layers) - 1; i >= 0; i-- {
		k = m.modernLayer(k, &enc.Layers[i], i)
	}
	lookup, start := m.modernNorm(k)
	table, id := m.two(lookup, "Gather")
	same(id, "input_ids")
	same(table, embed)
	enc.Fields = []string{m.weight(embed, 50368, 768), start[0], end[0], w[0], hn[0], m.weight(bias, 50368)}
	m.Shapes["logits"] = []string{dims[0], dims[1], "50368"}
	return enc
}

func (w *packer) modernEmbedding(table *Tensor) string {
	start := len(w.data) / 4
	rows, width := int(table.Dims[0]), int(table.Dims[1])
	w.data = slices.Grow(w.data, 4*rows*width)
	for base := 0; base < rows; base += 16 {
		for d := range width {
			for j := range 16 {
				x := table.float((base+j)*width + d)
				w.data = binary.LittleEndian.AppendUint32(w.data, math.Float32bits(x))
			}
		}
	}
	return fmt.Sprintf("w[%d:%d]", start, len(w.data)/4)
}
