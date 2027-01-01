package compiler

import (
	"fmt"
	"math"
	"slices"
	"strings"
)

type Encoder struct {
	Search, MiniLM, BGE, Modern bool
	Fields                      []string
	Layers                      []Layer
}
type Layer struct {
	Pre, Scale, Proj, In, Out []string
	QKV                       [3][]string
	Frequency                 string
	Local                     bool
}
type matcher struct {
	*Plan
	source         map[string]*Node
	search, miniLM bool
}

func signature(n *Node) string {
	check(!strings.ContainsAny(n.Op, " ="), "invalid op %q", n.Op)
	attrs := []string{}
	for _, a := range n.Attr {
		check(!strings.ContainsAny(a.Name, " ="), "invalid attribute %q", a.Name)
		check((a.Name == "epsilon" || a.Name == "alpha" || a.Name == "beta") == (a.Kind == 1), "wrong attribute type %q", a.Name)
		var v any
		switch a.Kind {
		case 1:
			v = a.F
		case 2:
			v = a.I
		case 7:
			v = a.Ints
		default:
			check(false, "unsupported attribute %q", a.Name)
		}
		attrs = append(attrs, fmt.Sprint(a.Name, "=", v))
	}
	slices.Sort(attrs)
	return strings.Join(append([]string{n.Op}, attrs...), " ")
}
func (m matcher) op(key, sig string, arity int) []string {
	n := m.source[key]
	check(n != nil, "expected %s at %q", sig, key)
	check(signature(n) == sig && len(n.In) == arity && len(n.Out) == 1, "at %q: expected %s with %d inputs, got %s", key, sig, arity, signature(n))
	return n.In
}
func (m matcher) one(k, s string) string           { return m.op(k, s, 1)[0] }
func (m matcher) two(k, s string) (string, string) { v := m.op(k, s, 2); return v[0], v[1] }
func same(x, y string)                             { check(x == y, "expected edge %q, got %q", y, x) }
func (m matcher) tensor(k string, kind int32, d ...int64) *Tensor {
	t := m.Constants[k]
	check(t != nil && t.Kind == kind && slices.Equal(t.Dims, d), "expected tensor %q type %d shape %v", k, kind, d)
	return t
}
func (m matcher) weight(k string, d ...int64) string { m.tensor(k, 1, d...); return k }
func (m matcher) ints(k string, want ...int64) {
	t := m.tensor(k, 7, int64(len(want)))
	for i, x := range want {
		check(t.integer(i) == x, "invalid vector %q", k)
	}
}
func (m matcher) index(k string, x int64) {
	check(m.tensor(k, 7).integer(0) == x, "invalid index %q", k)
}
func (m matcher) scalar(k string, x float32) {
	check(m.tensor(k, 1).float(0) == x, "invalid scalar %q", k)
}
func (m matcher) dim(k string, i int64) string {
	shape, index := m.two(k, "Gather axis=0")
	m.index(index, i)
	return m.one(shape, "Shape")
}
func (m matcher) norm(k string) (string, []string) {
	var params []string
	var sub string
	if m.search {
		mul, bias := m.two(k, "Add")
		div, scale := m.two(mul, "Mul")
		params = []string{m.weight(scale, 384), m.weight(bias, 384)}
		x, sqrt := m.two(div, "Div")
		variance, eps := m.two(m.one(sqrt, "Sqrt"), "Add")
		m.scalar(eps, 1e-12)
		sub, power := m.two(m.one(variance, "ReduceMean axes=[-1]"), "Pow")
		m.scalar(power, 2)
		same(sub, x)
		return m.center(sub, "ReduceMean axes=[-1]"), params
	}
	sub, scale := m.two(k, "SimplifiedLayerNormalization axis=-1 epsilon=1e-05 stash_type=1")
	return m.center(sub, "ReduceMean axes=[-1] keepdims=1"), []string{m.weight(scale, 256)}
}
func (m matcher) center(k, sig string) string {
	x, mean := m.two(k, "Sub")
	same(m.one(mean, sig), x)
	return x
}
func (m matcher) linear(k string, rows, cols int64) (string, []string) {
	var bias string
	if m.search {
		bias, k = m.two(k, "Add")
		m.weight(bias, cols)
	}
	x, w := m.two(k, "MatMul")
	params := []string{m.weight(w, rows, cols)}
	if m.search {
		params = append(params, bias)
	}
	return x, params
}

func matchEncoder(p *Plan, src map[string]*Node, g *Graph, sets map[string]int64) *Encoder {
	search := len(g.Inputs) == 3
	m := matcher{p, src, search, search && sets[""] == 14}
	inputs := []string{"input_ids", "attention_mask"}
	if search {
		inputs = append(inputs, "token_type_ids")
	}
	check(slices.Equal(inputs, p.Inputs) && len(p.Outputs) == 1, "unsupported encoder inputs or outputs")
	dims := p.Shapes[inputs[0]]
	check(len(dims) == 2 && dims[0] != dims[1], "invalid encoder dimensions")
	for _, v := range g.Inputs {
		for _, d := range v.Type.Tensor.Shape.Dims {
			check(d.Size == nil, "expected dynamic encoder dimensions")
		}
		check(v.Type.Tensor.Kind == 7 && slices.Equal(p.Shapes[v.Name], dims), "invalid encoder shape %q", v.Name)
	}
	if !search && len(sets) == 1 && sets[""] == 14 {
		return m.modern(dims)
	}
	check(m.miniLM || search && sets[""] == 11 || !search && sets[""] == 14 && sets["com.microsoft"] == 1, "unsupported encoder opset")
	count := 0
	for _, n := range p.Nodes {
		check(n.Domain == "" && n.Op != "FastGelu" || n.Domain == "com.microsoft" && n.Op == "FastGelu", "unsupported %s::%s", n.Domain, n.Op)
		if n.Op == "Softmax" {
			count++
		}
	}
	check(count > 0, "missing attention")
	enc := &Encoder{Search: search, MiniLM: m.miniLM, Layers: make([]Layer, count)}
	out := p.Outputs[0]
	k := out
	if search {
		p.Shapes[out] = []string{dims[0], dims[1], "384"}
	} else {
		p.Shapes[out] = []string{dims[0], "1"}
		gemm := m.op(k, "Gemm alpha=1 beta=1 transA=0 transB=1", 3)
		gelu, hn := m.norm(gemm[0])
		gather, head := m.linear(m.one(gelu, "FastGelu"), 256, 256)
		end, index := m.two(gather, "Gather axis=1")
		m.index(index, 0)
		x, scale := m.norm(end)
		k = x
		enc.Fields = []string{scale[0], head[0], hn[0], m.weight(gemm[1], 1, 256), m.weight(gemm[2], 1)}
	}
	for i := count - 1; i >= 0; i-- {
		l := &enc.Layers[i]
		if search {
			k = m.absolute(k, l)
		} else {
			k = m.rotary(k, l, i)
		}
	}
	emb, start := m.norm(k)
	fields := m.embeddings(emb)
	enc.Fields = append(append(fields, start...), enc.Fields...)
	return enc
}
func (m matcher) embeddings(k string) []string {
	if !m.search {
		w, id := m.two(k, "Gather axis=0")
		same(id, "input_ids")
		return []string{m.weight(w, 102400, 256)}
	}
	sum, pos := m.two(k, "Add")
	word, typ := m.two(sum, "Add")
	w, id := m.two(word, "Gather")
	same(id, "input_ids")
	t, id := m.two(typ, "Gather")
	same(id, "token_type_ids")
	p, slice := m.two(pos, "Gather")
	v := m.op(slice, "Slice", 5)
	table := m.tensor(v[0], 7, 1, 512)
	for i := range 512 {
		check(table.integer(i) == int64(i), "invalid positions")
	}
	m.ints(v[1], 0)
	m.ints(v[3], 1)
	m.ints(v[4], 1)
	same(m.dim(m.unsqueezeZero(v[2]), 1), "input_ids")
	vocab := int64(250037)
	if !m.miniLM && m.Constants[w] != nil && slices.Equal(m.Constants[w].Dims, []int64{30522, 384}) {
		vocab = 30522
	}
	return []string{m.weight(w, vocab, 384), m.weight(t, 2, 384), m.weight(p, 512, 384)}
}
func (m matcher) unsqueezeZero(k string) string {
	if m.miniLM {
		return m.unsqueeze(k, 0)
	}
	return m.one(k, "Unsqueeze axes=[0]")
}
func (m matcher) reshape(k, source string, dims ...int64) string {
	op := "Reshape"
	if m.miniLM {
		op = "Reshape allowzero=0"
	}
	x, shape := m.two(k, op)
	if source == "" || !m.miniLM {
		source = x
	}
	v := m.op(shape, "Concat axis=0", 2+len(dims))
	for i := range 2 {
		same(m.dim(m.unsqueezeZero(v[i]), int64(i)), source)
	}
	for i, d := range dims {
		m.ints(v[2+i], d)
	}
	return x
}
func (m matcher) gelu(k string) string {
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

func (m matcher) absolute(k string, l *Layer) string {
	end, scale := m.norm(k)
	l.Scale = scale
	reduced, skip := m.two(end, "Add")
	act, wo := m.linear(reduced, 1536, 384)
	l.Out = wo
	expanded := m.gelu(act)
	hidden, wi := m.linear(expanded, 384, 1536)
	same(hidden, skip)
	l.In = wi
	residual, pre := m.norm(hidden)
	l.Pre = pre
	projected, start := m.two(residual, "Add")
	merged, proj := m.linear(projected, 384, 384)
	l.Proj = proj
	soft, v := m.two(m.one(m.reshape(merged, start, 384), "Transpose perm=[0 2 1 3]"), "MatMul")
	var q, key string
	if m.miniLM {
		q, key = m.miniAttention(soft)
	} else {
		div, mask := m.two(m.one(soft, "Softmax axis=3"), "Add")
		sub, neg := m.two(mask, "Mul")
		m.scalar(neg, -math.MaxFloat32)
		one, cast := m.two(sub, "Sub")
		m.scalar(one, 1)
		same(m.one(m.one(m.one(cast, "Cast to=1"), "Unsqueeze axes=[2]"), "Unsqueeze axes=[1]"), "attention_mask")
		dot, d := m.two(div, "Div")
		m.scalar(d, float32(math.Sqrt(32)))
		q, key = m.two(dot, "MatMul")
	}
	for i, edge := range []string{q, key, v} {
		perm := "Transpose perm=[0 2 1 3]"
		if i == 1 {
			perm = "Transpose perm=[0 2 3 1]"
		}
		input, params := m.linear(m.reshape(m.one(edge, perm), "", 12, 32), 384, 384)
		same(input, start)
		l.QKV[i] = params
	}
	return start
}
