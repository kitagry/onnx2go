package compiler

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"strconv"
)

type Plan struct {
	StaticEmbedding     *Tensor
	ImageInput          string
	Inputs, Outputs     []string
	Shapes              map[string][]string
	Optional            map[string]bool
	Constants, Defaults map[string]*Tensor
	Nodes               []*Node
	Encoder             *Encoder
}
type invalid string

func check(ok bool, format string, args ...any) {
	if !ok {
		panic(invalid(fmt.Sprintf(format, args...)))
	}
}
func dimensions(v *Value) []string {
	check(v.Type != nil && v.Type.Tensor != nil && v.Type.Tensor.Shape != nil, "missing shape for %q", v.Name)
	var shape []string
	for _, d := range v.Type.Tensor.Shape.Dims {
		if d.Size != nil {
			check(*d.Size > 0 && d.Symbol == "", "invalid dimension for %q", v.Name)
			shape = append(shape, strconv.FormatInt(*d.Size, 10))
		} else {
			_, err := strconv.Atoi(d.Symbol)
			check(d.Symbol != "" && err != nil, "invalid dimension for %q", v.Name)
			shape = append(shape, d.Symbol)
		}
	}
	return shape
}

func matchesDefault(dims, shape []string) bool {
	if len(dims) != len(shape) {
		return false
	}
	symbols := map[string]string{}
	for i, d := range dims {
		if _, err := strconv.Atoi(d); err == nil {
			if d != shape[i] {
				return false
			}
		} else {
			if size, ok := symbols[d]; ok && size != shape[i] {
				return false
			}
			symbols[d] = shape[i]
		}
	}
	return true
}

func validateTensor(t *Tensor) []string {
	check(t.Location == 0 && len(t.External) == 0, "external tensor %q", t.Name)
	check(t.Kind == 1 || t.Kind == 7 || t.Kind == 3, "unsupported tensor type %d", t.Kind)
	var shape []string
	size := 1
	for _, d := range t.Dims {
		check(d > 0 && d <= int64(math.MaxInt/8/size), "invalid dimension for %q", t.Name)
		size *= int(d)
		shape = append(shape, strconv.FormatInt(d, 10))
	}
	check(t.Kind == 3 || len(t.Int32s) == 0, "unsupported int32_data for %q", t.Name)
	if t.Kind == 3 {
		check(len(t.Ints) == 0 && len(t.Floats) == 0 && (len(t.Raw) == size && len(t.Int32s) == 0 || len(t.Raw) == 0 && len(t.Int32s) == size), "invalid INT8 data %q", t.Name)
		for _, v := range t.Int32s {
			check(v >= -128 && v <= 127, "invalid INT8 value %q", t.Name)
		}
	} else if t.Kind == 7 {
		check(len(t.Floats) == 0 && (len(t.Raw) == 8*size && len(t.Ints) == 0 || len(t.Raw) == 0 && len(t.Ints) == size), "invalid int64 data %q", t.Name)
	} else {
		check(len(t.Ints) == 0 && (len(t.Raw) == 4*size && len(t.Floats) == 0 || len(t.Raw) == 0 && len(t.Floats) == size), "invalid FP32 data %q", t.Name)
		for i := range size {
			check(math.Float32bits(t.float(i))&0x7f800000 != 0x7f800000, "nonfinite tensor %q", t.Name)
		}
	}
	return shape
}
func (t *Tensor) float(i int) float32 {
	if len(t.Raw) > 0 {
		return math.Float32frombits(binary.LittleEndian.Uint32(t.Raw[4*i:]))
	}
	return t.Floats[i]
}
func (t *Tensor) integer(i int) int64 {
	if len(t.Raw) > 0 {
		return int64(binary.LittleEndian.Uint64(t.Raw[8*i:]))
	}
	return t.Ints[i]
}

func Analyze(m *Model) (*Plan, error) { return analyze(m, false) }

func analyze(m *Model, bert bool) (plan *Plan, err error) {
	defer func() {
		if v := recover(); v != nil {
			if msg, ok := v.(invalid); ok {
				plan = nil
				err = fmt.Errorf("%s", msg)
			} else {
				panic(v)
			}
		}
	}()
	check(m != nil && m.Graph != nil && len(m.Functions) == 0, "expected graph without functions")
	g := m.Graph
	check(len(g.Sparse) == 0 && len(g.Outputs) > 0, "unsupported sparse graph or missing output")
	sets := map[string]int64{}
	for _, s := range m.Sets {
		check(sets[s.Domain] == 0 && s.Version > 0, "invalid opset %q", s.Domain)
		sets[s.Domain] = s.Version
	}
	check(sets[""] >= 11 && sets[""] <= 18, "unsupported opset %d", sets[""])
	if bert {
		check(len(sets) == 1 && sets[""] == 14 && len(g.Inputs) == 3, "expected three BERT inputs and default opset 14")
	} else if len(g.Outputs) == 1 && g.Outputs[0].Name == "sentence_embedding" && len(g.Nodes) > 0 && g.Nodes[len(g.Nodes)-1].Op == "Loop" {
		return analyzeStaticEmbedding(m), nil
	}
	p := &Plan{Optional: map[string]bool{}, Defaults: map[string]*Tensor{}, Shapes: map[string][]string{}, Constants: map[string]*Tensor{}}
	source := map[string]*Node{}
	define := func(key string, n *Node) {
		_, exists := source[key]
		check(key != "" && !exists, "empty or duplicate value %q", key)
		source[key] = n
	}
	inputs := slices.Clone(g.Inputs)
	for i, v := range inputs {
		define(v.Name, nil)
		if v.Type != nil && v.Type.Optional != nil {
			elem := v.Type.Optional.Elem
			check(sets[""] >= 15 && v.Type.Tensor == nil && elem != nil && elem.Optional == nil && elem.Tensor != nil && elem.Tensor.Kind == 1, "unsupported optional input %q", v.Name)
			p.Optional[v.Name] = true
			v = &Value{Name: v.Name, Type: elem}
			inputs[i] = v
		}
		p.Inputs = append(p.Inputs, v.Name)
		p.Shapes[v.Name] = dimensions(v)
	}
	for _, t := range g.Weights {
		shape := validateTensor(t)
		if slices.Contains(p.Inputs, t.Name) {
			check(!p.Optional[t.Name] && t.Kind == 1 && inputs[0].Type.Tensor.Kind == 1 && matchesDefault(p.Shapes[t.Name], shape) && p.Defaults[t.Name] == nil, "invalid default input %q", t.Name)
			p.Defaults[t.Name] = t
			continue
		}
		p.Shapes[t.Name] = shape
		define(t.Name, nil)
		p.Constants[t.Name] = t
	}
	for i, n := range g.Nodes {
		check(len(n.Out) > 0, "node %d %s missing output", i, n.Op)
		for _, k := range n.Out {
			define(k, n)
		}
		if n.Domain == "" && n.Op == "Constant" {
			check(len(n.In) == 0 && len(n.Out) == 1 && len(n.Attr) == 1 && n.Attr[0].Name == "value" && n.Attr[0].Kind == 4 && n.Attr[0].T != nil, "invalid Constant at node %d", i)
			t := n.Attr[0].T
			p.Shapes[n.Out[0]] = validateTensor(t)
			p.Constants[n.Out[0]] = t
		}
	}
	folded := map[string]bool{}
	seen := map[*Node]int{}
	var visit func(string)
	visit = func(k string) {
		n, ok := source[k]
		check(ok, "missing value %q", k)
		if n == nil || seen[n] == 2 {
			return
		}
		check(seen[n] == 0, "cycle at %q", k)
		seen[n] = 1
		dq := n.Domain == "" && n.Op == "DequantizeLinear"
		in := n.In
		if (dq || n.Domain == "" && n.Op == "Gemm") && len(in) == 3 && in[2] == "" {
			in = in[:2]
		}
		for _, x := range in {
			visit(x)
		}
		seen[n] = 2
		if dq {
			t := p.dequantize(n, in, sets[""])
			p.Shapes[k] = validateTensor(t)
			p.Constants[k] = t
			for _, k := range in {
				folded[k] = true
			}
		}
		if p.Constants[k] == nil {
			p.Nodes = append(p.Nodes, n)
		}
	}
	for _, v := range g.Outputs {
		check(!slices.Contains(p.Outputs, v.Name), "duplicate output")
		visit(v.Name)
		p.Outputs = append(p.Outputs, v.Name)
	}
	check(len(seen) == len(g.Nodes), "unreachable node")
	for _, n := range p.Nodes {
		for _, in := range n.In {
			delete(folded, in)
		}
	}
	for _, out := range p.Outputs {
		delete(folded, out)
	}
	for k := range folded {
		delete(p.Constants, k)
		delete(p.Shapes, k)
	}
	for k, t := range p.Constants {
		check(t.Kind != 3, "unsupported INT8 use %q", k)
	}
	if len(g.Inputs) > 0 && inputs[0].Type.Tensor.Kind == 7 {
		check(len(p.Optional) == 0, "unsupported optional encoder input")
		p.Encoder = matchEncoder(p, source, g, sets, bert)
	} else {
		check(!bert, "expected INT64 BERT inputs")
		if len(inputs) == 1 && inputs[0].Type.Tensor.Kind == 1 && len(p.Shapes[p.Inputs[0]]) == 4 {
			p.flattenImage(sets[""])
		}
		for i, v := range inputs {
			check(v.Type.Tensor.Kind == 1 && len(p.Shapes[p.Inputs[i]]) == 2, "expected FP32 matrix %q", v.Name)
		}
		for k, t := range p.Constants {
			check(t.Kind == 1 && (len(t.Dims) == 1 || len(t.Dims) == 2), "expected FP32 vector or matrix %q", k)
		}
		p.expandDense(source, sets[""])
		for i, n := range p.Nodes {
			op, ok := operators[n.Op]
			check(ok && n.Domain == "" && len(n.Attr) == 0 && len(n.In) == op.arity && len(n.Out) == 1, "node %d %s::%s (%q): unsupported operator or signature", i, n.Domain, n.Op, n.Out[0])
			for _, k := range n.In {
				check(p.Optional[k] == (n.Op == "OptionalGetElement"), "invalid optional input %q at %s", k, n.Op)
			}
			a := p.Shapes[n.In[0]]
			b := p.Shapes[n.In[len(n.In)-1]]
			if orig := source[n.Out[0]]; orig != nil && orig.Op == "BatchNormalization" {
				check(len(p.Shapes[orig.In[0]]) == 2, "expected matrix for BatchNormalization")
			}
			shape := op.infer(a, b)
			check(shape != nil, "shape mismatch at %s %q: %v %v", n.Op, n.Out[0], a, b)
			p.Shapes[n.Out[0]] = shape
		}
	}
	for _, v := range g.Outputs {
		check(!p.Optional[v.Name] && (v.Type == nil || v.Type.Optional == nil), "unsupported optional output %q", v.Name)
		shape := dimensions(v)
		check(p.Encoder != nil || len(shape) == 2, "expected matrix output shape for %q", v.Name)
		check(v.Type.Tensor.Kind == 1 && slices.Equal(shape, p.Shapes[v.Name]), "output shape mismatch %q: %v vs %v", v.Name, shape, p.Shapes[v.Name])
	}
	return p, nil
}

type operator struct {
	arity int
	infer func([]string, []string) []string
}

var operators = map[string]operator{
	"OptionalGetElement": {1, func(a, b []string) []string { return a }},
	"Add":                {2, broadcast}, "Mul": {2, broadcast}, "Relu": {1, func(a, b []string) []string { return a }},
	"Softmax": {1, func(a, b []string) []string {
		if len(a) != 2 {
			return nil
		}
		return a
	}},
	"MatMul": {2, func(a, b []string) []string {
		if len(a) == 2 && len(b) == 2 && a[1] == b[0] {
			return []string{a[0], b[1]}
		}
		return nil
	}},
}

func broadcast(a, b []string) []string {
	if len(a) < len(b) {
		a, b = b, a
	}
	if slices.Equal(a, b) || len(a) == 2 && a[1] == b[len(b)-1] && (len(b) == 1 || b[0] == "1") {
		return a
	}
	if len(a) == 2 && len(b) == 2 && a[0] == "1" && a[1] == b[1] {
		return b
	}
	return nil
}
