package compiler

import (
	"encoding/binary"
	"math"
	"reflect"
	"slices"
)

type staticGraph struct {
	nodes []*Node
	names map[string]bool
}

func (g *staticGraph) define(name string) {
	check(name != "" && !g.names[name], "invalid static embedding name %q", name)
	g.names[name] = true
}

func (g *staticGraph) take(op string, in []string, attrs ...*Attribute) string {
	check(len(g.nodes) > 0, "missing %s", op)
	n := g.nodes[0]
	g.nodes = g.nodes[1:]
	check(n.Op == op && n.Domain == "" && slices.Equal(n.In, in) && len(n.Out) == 1 && reflect.DeepEqual(n.Attr, attrs), "unexpected static embedding node, expected %s", op)
	g.define(n.Out[0])
	return n.Out[0]
}

func (g *staticGraph) constant(kind int32, v int64, dims ...int64) string {
	raw := binary.LittleEndian.AppendUint64(nil, uint64(v))
	switch kind {
	case 6:
		raw = raw[:4]
	case 9:
		raw = raw[:1]
	}
	return g.take("Constant", nil, &Attribute{Name: "value", Kind: 4, T: &Tensor{Kind: kind, Dims: dims, Raw: raw}})
}

func staticInt(name string, v int64) *Attribute     { return &Attribute{Name: name, Kind: 2, I: v} }
func staticInts(name string, v ...int64) *Attribute { return &Attribute{Name: name, Kind: 7, Ints: v} }

func staticValue(v *Value, kind int32, dims ...string) {
	check(slices.Equal(dimensions(v), dims) && v.Type.Optional == nil && v.Type.Tensor.Kind == kind, "invalid static embedding value %q", v.Name)
}

func analyzeStaticEmbedding(m *Model) *Plan {
	graph := m.Graph
	check(len(m.Sets) == 1 && m.Sets[0].Version == 14 && len(graph.Inputs) == 2 && len(graph.Weights) == 1, "invalid static embedding graph")
	g := staticGraph{graph.Nodes, map[string]bool{}}
	inputs := []string{"input_ids", "attention_mask"}
	shapes := map[string][]string{"sentence_embedding": {"batch_size", "1024"}}
	for i, v := range graph.Inputs {
		check(v.Name == inputs[i], "invalid static embedding input")
		staticValue(v, 7, "batch_size", "sequence_length")
		g.define(v.Name)
		shapes[v.Name] = dimensions(v)
	}
	const dim = "Loopsentence_embedding_dim_1"
	staticValue(graph.Outputs[0], 1, "batch_size", dim)
	w := graph.Weights[0]
	check(slices.Equal(w.Dims, []int64{32768, 1024}) && w.Kind == 1, "invalid static embedding table")
	g.define(w.Name)
	vector := func(v int64) string { return g.constant(7, v, 1) }
	eq := g.take("Equal", []string{inputs[1], g.constant(7, 1)})
	nz := g.take("NonZero", []string{eq})
	indices := g.take("Transpose", []string{nz}, staticInts("perm", 1, 0))
	ids := g.take("GatherND", []string{inputs[0], indices})
	counts := g.take("ReduceSum", []string{inputs[1], vector(1)}, staticInt("keepdims", 0))
	axis := vector(0)
	prefix := g.take("Slice", []string{counts, vector(0), vector(-1), axis, vector(1)})
	sums := g.take("CumSum", []string{prefix, g.constant(6, 0)})
	starts := g.take("Concat", []string{vector(0), sums}, staticInt("axis", 0))
	cond := g.constant(9, 1)
	sliceAxis := vector(0)
	length := func(x string) string {
		shape := g.take("Shape", []string{x})
		return g.take("Gather", []string{shape, g.constant(7, 0)}, staticInt("axis", 0))
	}
	last := g.take("Unsqueeze", []string{length(ids), vector(0)})
	offsets := g.take("Concat", []string{starts, last}, staticInt("axis", 0))
	axis = vector(0)
	ends := g.take("Slice", []string{offsets, vector(1), vector(math.MaxInt64), axis, vector(1)})
	trips := length(ends)
	check(len(g.nodes) == 1 && len(g.nodes[0].Attr) == 1, "expected static embedding loop")
	body := g.nodes[0].Attr[0].Graph
	check(body != nil && len(body.Inputs) == 2 && len(body.Outputs) == 2 && len(body.Weights) == 0 && len(body.Sparse) == 0, "invalid static embedding loop")
	out := g.take("Loop", []string{trips, cond}, &Attribute{Name: "body", Kind: 5, Graph: body})
	check(out == graph.Outputs[0].Name, "invalid loop output")
	g.nodes = body.Nodes
	staticValue(body.Inputs[0], 7)
	staticValue(body.Inputs[1], 9)
	staticValue(body.Outputs[0], 9)
	staticValue(body.Outputs[1], 1, dim)
	i := body.Inputs[0].Name
	g.define(i)
	g.define(body.Inputs[1].Name)
	lo := g.take("Gather", []string{offsets, i}, staticInt("axis", 0))
	hi := g.take("Gather", []string{ends, i}, staticInt("axis", 0))
	lo = g.take("Unsqueeze", []string{lo, vector(0)})
	hi = g.take("Unsqueeze", []string{hi, vector(0)})
	row := g.take("Slice", []string{ids, lo, hi, sliceAxis})
	values := g.take("Gather", []string{w.Name, row}, staticInt("axis", 0))
	mean := g.take("ReduceMean", []string{values}, staticInts("axes", 0), staticInt("keepdims", 0))
	next := g.take("Cast", []string{cond}, staticInt("to", 9))
	check(len(g.nodes) == 0 && next == body.Outputs[0].Name && mean == body.Outputs[1].Name, "invalid loop results")
	validateTensor(w)
	return &Plan{StaticEmbedding: w, Inputs: inputs, Outputs: []string{out}, Shapes: shapes}
}
