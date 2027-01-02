package compiler

import (
	"fmt"
	"reflect"
	"slices"
)

type rowLoop struct {
	trip, cond, starts, ends, ids, axis, table string
	row, output                                *Value
}

// Captures are uses for graph analyses, not additional ONNX Loop arguments.
func (p rowLoop) analysis(n *Node) *Node {
	c := *n
	c.In = append(slices.Clone(n.In), p.starts, p.ends, p.ids, p.axis, p.table, p.cond)
	return &c
}

func rowLoops(g *Graph) (*Graph, map[*Node]rowLoop) {
	if !slices.ContainsFunc(g.Nodes, func(n *Node) bool { return n.Op == "Loop" }) {
		return g, nil
	}
	graph := *g
	graph.Nodes = slices.Clone(g.Nodes)
	loops := map[*Node]rowLoop{}
	outputs := map[string]*Value{}
	for _, v := range g.Outputs {
		outputs[v.Name] = v
	}
	outer := map[string]bool{}
	for _, v := range g.Inputs {
		outer[v.Name] = true
	}
	for _, w := range g.Weights {
		outer[w.Name] = true
	}
	constants := map[string]*Tensor{}
	for i, n := range g.Nodes {
		switch n.Op {
		case "Constant":
			if len(n.Out) == 1 {
				constants[n.Out[0]] = loopConstant(n)
			}
		case "Loop":
			p := matchRowLoop(n, outer, constants)
			p.output = outputs[n.Out[0]]
			graph.Nodes[i] = p.analysis(n)
			loops[graph.Nodes[i]] = p
		case "LayerNormalization":
			copyNode := *n
			graph.Nodes[i] = &copyNode
		}
		for _, k := range n.Out {
			outer[k] = true
		}
	}
	return &graph, loops
}

func loopConstant(n *Node) *Tensor {
	if len(n.In) != 0 || len(n.Attr) != 1 {
		return nil
	}
	a := n.Attr[0]
	if a.Name != "value" || a.Kind != 4 || a.Graph != nil || a.I != 0 || a.F != 0 || len(a.Ints) != 0 {
		return nil
	}
	return a.T
}

func loopZero(t *Tensor) {
	check(t != nil && t.Kind == 7 && slices.Equal(t.Dims, []int64{1}) && len(t.Strings) == 0 && len(t.Uints) == 0 && len(t.Doubles) == 0, "expected INT64 Loop axis")
	validateTensor(t)
	check(t.integer(0) == 0, "expected zero Loop axis")
}

func matchRowLoop(n *Node, outer map[string]bool, constants map[string]*Tensor) rowLoop {
	check(len(n.In) == 2 && len(n.Out) == 1 && len(n.Attr) == 1, "unsupported Loop arity")
	a := n.Attr[0]
	b := a.Graph
	check(b != nil && reflect.DeepEqual(a, &Attribute{Name: "body", Kind: 5, Graph: b}) && len(b.Inputs) == 2 && len(b.Outputs) == 2 && len(b.Nodes) == 10 && len(b.Weights) == 0 && len(b.Sparse) == 0, "unsupported Loop body")
	for i, v := range []*Value{b.Inputs[0], b.Inputs[1], b.Outputs[0], b.Outputs[1]} {
		rank := len(dimensions(v))
		check(v.Type.Optional == nil && v.Type.Tensor.Kind == []int32{7, 9, 9, 1}[i] && rank == []int{0, 0, 0, 1}[i], "invalid Loop signature")
	}
	local := map[string]bool{}
	define := func(k string) {
		check(k != "" && !local[k] && !outer[k] && k != n.Out[0], "invalid Loop name %q", k)
		local[k] = true
	}
	define(b.Inputs[0].Name)
	define(b.Inputs[1].Name)
	for _, v := range b.Nodes {
		check(v.Domain == "" && len(v.Out) == 1, "invalid Loop node")
		for _, k := range v.In {
			check(k != "" && (local[k] || outer[k]), "unknown Loop input %q", k)
		}
		define(v.Out[0])
	}
	body := b.Nodes
	for j, count := range []int{2, 2, 0, 2, 0, 2, 4, 2, 1, 1} {
		check(len(body[j].In) == count, "invalid Loop body arity")
	}
	p := rowLoop{trip: n.In[0], cond: n.In[1], starts: body[0].In[0], ends: body[1].In[0], ids: body[6].In[0], axis: body[6].In[3], table: body[7].In[0], row: b.Outputs[1]}
	for _, k := range []string{p.trip, p.cond, p.starts, p.ends, p.ids, p.axis, p.table} {
		check(k != "" && outer[k], "expected outer Loop value %q", k)
	}
	cond := constants[p.cond]
	check(cond != nil && cond.Kind == 9, "expected constant Loop condition")
	boolConstant(cond)
	check(len(cond.Raw) == 1 && cond.Raw[0] == 1 || len(cond.Int32s) == 1 && cond.Int32s[0] == 1, "expected true Loop condition")
	loopZero(constants[p.axis])
	for _, j := range []int{2, 4} {
		check(body[j].Op == "Constant", "expected Loop constant")
		loopZero(loopConstant(body[j]))
	}
	match := func(j int, op string, in []string, attrs ...*Attribute) string {
		v := body[j]
		check(v.Op == op && slices.Equal(v.In, in) && len(v.Attr) == len(attrs), "unsupported Loop body node %d", j)
		for _, want := range attrs {
			check(slices.ContainsFunc(v.Attr, func(got *Attribute) bool { return reflect.DeepEqual(got, want) }), "invalid Loop attribute %s", want.Name)
		}
		return v.Out[0]
	}
	axis := &Attribute{Name: "axis", Kind: 2}
	i := b.Inputs[0].Name
	start := match(0, "Gather", []string{p.starts, i}, axis)
	end := match(1, "Gather", []string{p.ends, i}, axis)
	lo := match(3, "Unsqueeze", []string{start, body[2].Out[0]})
	hi := match(5, "Unsqueeze", []string{end, body[4].Out[0]})
	row := match(6, "Slice", []string{p.ids, lo, hi, p.axis})
	matrix := match(7, "Gather", []string{p.table, row}, axis)
	mean := match(8, "ReduceMean", []string{matrix}, &Attribute{Name: "axes", Kind: 7, Ints: []int64{0}}, &Attribute{Name: "keepdims", Kind: 2})
	next := match(9, "Cast", []string{p.cond}, &Attribute{Name: "to", Kind: 2, I: 9})
	check(next == b.Outputs[0].Name && mean == p.row.Name, "invalid Loop results")
	return p
}

func (a *aotGenerator) emitRowLoop(i int, n *Node, p rowLoop, allowEmpty bool) {
	input := func(k string, kind int32, rank int) aotValue {
		v := a.lookup(k)
		check(v.kind == kind && (v.shape == nil || len(v.shape) == rank), "invalid Loop input %q", k)
		return v
	}
	trip := input(p.trip, 7, 0)
	starts, ends, ids := input(p.starts, 7, 1), input(p.ends, 7, 1), input(p.ids, 7, 1)
	table := input(p.table, 1, 2)
	width := a.shape(p.row)[0]
	if table.shape != nil && table.shape[1] > 0 && width > 0 {
		check(table.shape[1] == width, "Loop scan width mismatch")
	}
	var scan []int
	if p.output != nil {
		scan = a.shape(p.output)
		check(len(scan) == 2, "invalid Loop scan rank")
	}
	a.sources["loopRows"] = true
	name := fmt.Sprintf("v%d", i)
	fmt.Fprintf(&a.code, "%s,err:=loopRows(ctx,%s,%s,%s,%s,%s,%d,%#v,dims,%t);if err!=nil{return Output{},err}\n", name, trip.expr, starts.expr, ends.expr, ids.expr, table.expr, width, scan, allowEmpty)
	fmt.Fprintf(&a.code, "if err:=validate(%s,[]int{%s.Shape[0],%d},dims);err!=nil{return Output{},err}\n", name, name, width)
	for j, d := range scan {
		if d < 0 {
			fmt.Fprintf(&a.code, "dims[%d]=%s.Shape[%d]\n", d, name, j)
		}
	}
	a.define(n.Out[0], aotValue{name, 1, []int{0, width}})
}

func selectedIDs(g *Graph, loops map[*Node]rowLoop, calls map[*Node]string) map[*Node]bool {
	if len(loops) == 0 {
		return nil
	}
	uses := map[string]int{}
	producers := map[string]*Node{}
	shaped := map[string]bool{}
	for _, v := range g.Outputs {
		uses[v.Name]++
	}
	for _, n := range g.Nodes {
		for _, key := range n.In {
			uses[key]++
		}
		if len(n.Out) != 1 || n.Out[0] == "" || n.Domain != "" {
			continue
		}
		producers[n.Out[0]] = n
		if n.Op == "Shape" && len(n.In) == 1 && len(n.Attr) == 0 {
			shaped[n.In[0]] = true
		}
	}
	selected := map[*Node]bool{}
	for _, n := range g.Nodes {
		p, ok := loops[n]
		if !ok || uses[p.ids] != 2 || !shaped[p.ids] {
			continue
		}
		gather := producers[p.ids]
		if gather == nil || gather.Op != "GatherND" || len(gather.In) != 2 || uses[gather.In[1]] != 1 {
			continue
		}
		if len(gather.Attr) != 0 && !reflect.DeepEqual(gather.Attr, []*Attribute{{Name: "batch_dims", Kind: 2}}) {
			continue
		}
		trans := producers[gather.In[1]]
		if trans == nil || trans.Op != "Transpose" || len(trans.In) != 1 || uses[trans.In[0]] != 1 {
			continue
		}
		if !reflect.DeepEqual(trans.Attr, []*Attribute{{Name: "perm", Kind: 7, Ints: []int64{1, 0}}}) {
			continue
		}
		nz := producers[trans.In[0]]
		if nz == nil || nz.Op != "NonZero" || len(nz.In) != 1 || len(nz.Attr) != 0 {
			continue
		}
		calls[nz] = "loopNonZero"
		calls[trans] = "loopTranspose"
		calls[gather] = "loopGatherND"
		selected[n] = true
	}
	return selected
}
