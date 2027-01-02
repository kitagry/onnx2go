package compiler

import (
	"fmt"
	"math"
	"slices"
	"strings"
)

func (a *aotGenerator) node(i int, n *Node, shapeOutputs map[string]bool, override string) {
	if n.Op == "LayerNormalization" && len(n.Out) <= 3 {
		for len(n.Out) > 1 && n.Out[len(n.Out)-1] == "" {
			n.Out = n.Out[:len(n.Out)-1]
		}
	}
	check(len(n.Out) > 0 && (len(n.Out) == 1 || n.Op == "Split"), "unsupported node %d %s", i, n.Op)
	attrs := map[string]*Attribute{}
	for _, v := range n.Attr {
		check(attrs[v.Name] == nil, "duplicate attribute")
		attrs[v.Name] = v
	}
	attr := func(name string, k int32) *Attribute {
		v := attrs[name]
		delete(attrs, name)
		check(v != nil && v.Kind == k, "invalid %s attribute %s", n.Op, name)
		return v
	}
	integer := func(name string, d int64) int64 {
		if attrs[name] == nil {
			return d
		}
		return attr(name, 2).I
	}
	var args []string
	var inputs []aotValue
	in := n.In
	if ((n.Op == "Squeeze" || n.Op == "ReduceMean" && a.opset == 18) && len(in) == 2 || n.Op == "LayerNormalization" && len(in) == 3) && in[len(in)-1] == "" {
		in = in[:len(in)-1]
	}
	if n.Op == "Slice" && len(in) <= 5 {
		for len(in) > 3 && in[len(in)-1] == "" {
			in = in[:len(in)-1]
		}
	}
	for j, k := range in {
		if n.Op == "Slice" && j == 3 && k == "" {
			inputs = append(inputs, aotValue{kind: 7})
			args = append(args, "IntTensor{Shape:[]int{1},Data:[]int64{0}}")
			continue
		}
		x := a.lookup(k)
		inputs = append(inputs, x)
		args = append(args, x.expr)
	}
	arity := func(count int) { check(len(inputs) == count, "invalid %s arity at %d", n.Op, i) }
	kind := func(j int) int32 { return inputs[j].kind }
	types := func(ks ...int32) {
		arity(len(ks))
		for j, k := range ks {
			check(kind(j) == k, "invalid %s input %d", n.Op, j)
		}
	}
	var k int32
	var shape []int
	if len(inputs) > 0 {
		k = kind(0)
	}
	check(n.Op != "", "empty operator")
	op := strings.ToLower(n.Op[:1]) + n.Op[1:]
	axesAttr := func() string {
		axes := attr("axes", 7).Ints
		check(len(axes) > 0, "empty %s axes", n.Op)
		return fmt.Sprintf("IntTensor{Shape:[]int{%d},Data:%#v}", len(axes), axes)
	}
	lastAxis := func(fallback int64) string {
		d := integer("axis", fallback)
		shape = inputs[0].shape
		check(shape == nil || len(shape) > 0 && (d == -1 || d == int64(len(shape)-1)), "expected last axis at node %d", i)
		return fmt.Sprint(d)
	}
	fn := op
	switch n.Op {
	case "Constant":
		arity(0)
		x, ok := a.constants[attr("value", 4).T]
		check(ok && len(attrs) == 0, "invalid Constant")
		a.define(n.Out[0], x)
		return
	case "BatchNormalization":
		types(1, 1, 1, 1, 1)
		if a.opset >= 14 {
			check(integer("training_mode", 0) == 0, "unsupported BatchNormalization training mode")
		}
		if attrs["momentum"] != nil {
			attr("momentum", 1)
		}
		epsilon := float32(1e-5)
		if attrs["epsilon"] != nil {
			epsilon = attr("epsilon", 1).F
		}
		check(epsilon > 0 && !math.IsInf(float64(epsilon), 0), "invalid BatchNormalization epsilon")
		args = append(args, fmt.Sprint(epsilon))
		shape = []int{0, 0}
		if x := inputs[0].shape; x != nil {
			check(len(x) == 2, "expected BatchNormalization matrix")
			copy(shape, x)
		}
		for _, param := range inputs[1:] {
			if d := param.shape; d != nil {
				check(len(d) == 1 && (shape[1] <= 0 || d[0] <= 0 || shape[1] == d[0]), "BatchNormalization parameters")
				if shape[1] <= 0 {
					shape[1] = d[0]
				}
			}
		}
		for t, v := range a.constants {
			if v.expr == inputs[4].expr {
				for j := range int(t.Dims[0]) {
					check(t.float(j) >= 0, "negative variance")
				}
				break
			}
		}
	case "Flatten":
		types(1)
		check(integer("axis", 1) == 1, "unsupported Flatten axis")
		x := inputs[0].shape
		if x != nil {
			check(len(x) > 0, "Flatten rank")
			width, dynamic := 1, false
			for _, d := range x[1:] {
				if d <= 0 {
					dynamic = true
					continue
				}
				check(d <= (1<<30)/width, "oversized Flatten width")
				width *= d
			}
			check(x[0] <= (1<<30)/width, "oversized Flatten tensor")
			if dynamic {
				width = 0
			}
			shape = []int{x[0], width}
		}
	case "Gemm":
		types(1, 1, 1)
		check(integer("transA", 0) == 0 && integer("transB", 0) == 1, "unsupported Gemm transpose at node %d", i)
		for _, key := range []string{"alpha", "beta"} {
			check(attrs[key] == nil || attr(key, 1).F == 1, "unsupported Gemm %s at node %d", key, i)
		}
		x, w, b := inputs[0].shape, inputs[1].shape, inputs[2].shape
		check((x == nil || len(x) == 2) && (w == nil || len(w) == 2) && (b == nil || len(b) == 1), "Gemm rank at node %d", i)
		shape = []int{0, 0}
		if x != nil {
			shape[0] = x[0]
		}
		if w != nil {
			check(x == nil || x[1] <= 0 || w[1] <= 0 || x[1] == w[1], "Gemm inner dimension at node %d", i)
			shape[1] = w[0]
		}
		if b != nil {
			check(shape[1] <= 0 || b[0] <= 0 || shape[1] == b[0], "Gemm bias dimension at node %d", i)
			if shape[1] <= 0 {
				shape[1] = b[0]
			}
		}
	case "MatMul":
		a.sources["dynamic_arm64"] = true
		a.sources["dynamic_default"] = true
		a.sources["row_amd64"] = true
		a.sources["row_arm64"] = true
		a.sources["row_default"] = true
		a.sources["row_v3_amd64"] = true
		types(1, 1)
		if a.packed[n.In[1]] {
			fn = "packedProduct"
		}
		l, r := inputs[0].shape, inputs[1].shape
		if l != nil && r != nil {
			check(len(l) >= 2 && len(r) >= 2 && (l[len(l)-1] <= 0 || r[len(r)-2] <= 0 || l[len(l)-1] == r[len(r)-2]), "MatMul shape mismatch at node %d", i)
			batch := broadcastShape(l[:len(l)-2], r[:len(r)-2])
			shape = append(batch, l[len(l)-2], r[len(r)-1])
		}
		a.sources["broadcast"] = true
	case "Add", "Sub", "Mul", "Div", "Equal", "LessOrEqual":
		types(k, k)
		shape = broadcastShape(inputs[0].shape, inputs[1].shape)
		check(k == 1 || k == 7, "unsupported %s type", n.Op)
		if n.Op == "Equal" || n.Op == "LessOrEqual" {
			k = 9
		}
		if n.Op == "Div" && k == 1 && a.normalized[n.Out[0]] {
			op = "divForErf"
			fn = op
		} else {
			a.sources["binary"] = true
			a.sources["broadcast"] = true
		}
	case "Where":
		arity(3)
		k = kind(1)
		types(9, k, k)
		a.sources["broadcast"] = true
	case "FastGelu", "Relu", "Erf", "Cos", "Sin", "Neg", "Sqrt":
		types(1)
		shape = inputs[0].shape
	case "Abs":
		types(7)
	case "Not":
		types(9)
	case "Shape":
		arity(1)
		k = 7
		if inputs[0].shape != nil {
			shape = []int{len(inputs[0].shape)}
		}
	case "Cast":
		arity(1)
		target := integer("to", 0)
		typ := map[int64]string{1: "float32", 7: "int64", 9: "bool"}[target]
		check(typ != "", "unsupported Cast type")
		fn += "[" + typ + "]"
		k = int32(target)
	case "NonZero":
		types(9)
		check(a.opset == 14 && (inputs[0].shape == nil || len(inputs[0].shape) == 2), "expected NonZero matrix in opset 14")
		k = 7
		shape = []int{2, -len(a.symbols) - i - 1}
	case "GatherND":
		types(7, 7)
		check(!shapeOutputs[n.In[0]] && !shapeOutputs[n.In[1]], "GatherND rank")
		check(a.opset == 14 && integer("batch_dims", 0) == 0, "unsupported GatherND opset or attributes")
		x, ids := inputs[0].shape, inputs[1].shape
		check(x == nil || len(x) == 2, "expected GatherND matrix")
		if ids != nil {
			check(len(ids) == 2 && (ids[1] <= 0 || ids[1] == 2), "expected GatherND index pairs")
			shape = []int{ids[0]}
		}
	case "Gather":
		types(k, 7)
		axis := integer("axis", 0)
		check(axis == 0 || axis == 1, "unsupported Gather axis")
		if axis == 1 {
			check(!shapeOutputs[n.In[0]], "Gather rank")
			op = "gatherAxisOne"
			fn = op
			x, ids := inputs[0].shape, inputs[1].shape
			if x != nil {
				check(len(x) >= 2, "Gather rank")
				if ids != nil {
					shape = slices.Concat(x[:1], ids, x[2:])
				}
			}
		}
	case "Range":
		types(7, 7, 7)
		op = "sequence"
		fn = op
	case "ConstantOfShape":
		types(7)
		if attrs["value"] == nil {
			k = 1
			args = append(args, "Tensor{Shape:[]int{1},Data:[]float32{0}}")
		} else {
			x, ok := a.constants[attr("value", 4).T]
			check(ok && slices.Equal(x.shape, []int{1}), "invalid ConstantOfShape")
			args = append(args, x.expr)
			k = x.kind
		}
		a.sources["dims"] = true
	case "Expand":
		types(k, 7)
		a.sources["dims"] = true
		a.sources["broadcast"] = true
	case "Reshape":
		types(k, 7)
		if a.opset >= 14 {
			switch integer("allowzero", 0) {
			case 0:
			case 1:
				for t, v := range a.constants {
					if v.expr != inputs[1].expr {
						continue
					}
					check(len(t.Dims) == 1, "expected Reshape vector")
					shape = make([]int, t.Dims[0])
					size := int64(1)
					for j := range shape {
						d := t.integer(j)
						check(d > 0 && d <= (1<<30)/size, "invalid Reshape dimension")
						size *= d
						shape[j] = int(d)
					}
					break
				}
				check(shape != nil, "expected constant Reshape shape for allowzero=1")
			default:
				panic(invalid("unsupported Reshape allowzero"))
			}
		}
	case "Unsqueeze", "Squeeze":
		if a.opset == 11 && (n.Op == "Unsqueeze" || attrs["axes"] != nil) {
			args = append(args, axesAttr())
		} else if n.Op == "Squeeze" && len(inputs) == 1 {
			args = append(args, "IntTensor{}")
		} else {
			types(k, 7)
		}
		a.sources["axis"] = true
	case "Slice":
		check(len(inputs) >= 3 && len(inputs) <= 5, "invalid Slice arity")
		for _, v := range inputs[1:] {
			check(v.kind == 7, "invalid Slice argument")
		}
		a.sources["axis"] = true
	case "Concat":
		check(len(inputs) > 0, "empty Concat")
		for _, x := range inputs {
			check(x.kind == k, "Concat type mismatch")
		}
		args = append([]string{fmt.Sprint(attr("axis", 2).I)}, args...)
		a.sources["axis"] = true
	case "Split":
		types(k, 7)
		args = append(args, fmt.Sprint(integer("axis", 0)), fmt.Sprint(len(n.Out)))
		a.sources["axis"] = true
	case "Transpose":
		if attrs["perm"] == nil {
			args = append(args, "nil")
		} else {
			perm := attr("perm", 7).Ints
			check(len(perm) > 0, "empty permutation")
			args = append(args, fmt.Sprintf("%#v", perm))
		}
		arity(1)
	case "Softmax":
		types(1)
		axis := int64(-1)
		if a.opset == 11 {
			axis = 1
		}
		args = append(args, lastAxis(axis))
	case "Pow":
		types(1, 1)
		shape = broadcastShape(inputs[0].shape, inputs[1].shape)
		a.sources["binary"] = true
		a.sources["broadcast"] = true
	case "CumSum":
		types(7, 7)
		check(a.opset == 14 && integer("exclusive", 0) == 0 && integer("reverse", 0) == 0, "unsupported CumSum opset or attributes")
		shape = inputs[0].shape
		check((shape == nil || len(shape) == 1) && len(inputs[1].shape) == 0, "expected CumSum vector and scalar axis")
		for t, v := range a.constants {
			if v.expr == inputs[1].expr {
				axis := t.integer(0)
				check(axis == 0 || axis == -1, "invalid CumSum axis")
				break
			}
		}
	case "ReduceSum":
		check(a.opset >= 13, "unsupported ReduceSum opset")
		types(7, 7)
		keep := integer("keepdims", 1)
		check((keep == 0 || keep == 1) && integer("noop_with_empty_axes", 0) == 0, "unsupported ReduceSum attributes")
		shape = slices.Clone(inputs[0].shape)
		check(shape == nil || len(shape) > 0, "cannot ReduceSum a scalar")
		dims := inputs[1].shape
		check(dims == nil || len(dims) == 1 && dims[0] <= 1, "expected one ReduceSum axis at node %d", i)
		for t, v := range a.constants {
			if v.expr == inputs[1].expr {
				axis := t.integer(0)
				check(axis == -1 || axis >= 0 && (shape == nil || axis == int64(len(shape)-1)), "expected last axis for ReduceSum at node %d", i)
				break
			}
		}
		if shape != nil {
			if keep == 1 {
				shape[len(shape)-1] = 1
			} else {
				shape = shape[:len(shape)-1]
			}
		}
		args = append(args, fmt.Sprint(keep == 1))
	case "ReduceMean":
		if a.opset == 14 && attrs["axes"] != nil && slices.Equal(attrs["axes"].Ints, []int64{0}) && attrs["keepdims"] != nil && attrs["keepdims"].I == 0 {
			types(1)
			dims := inputs[0].shape
			if dims == nil || len(dims) == 2 {
				attr("axes", 7)
				attr("keepdims", 2)
				if dims != nil {
					shape = slices.Clone(dims[1:])
				}
				a.sources["reduceMean"] = true
				a.sources["axis"] = true
				op = "reduceMeanRows"
				fn = op
				break
			}
		}
		hasAxis := len(inputs) == 2 || attrs["axes"] != nil
		checkAxis := func(axis int64) {
			shape := inputs[0].shape
			check(axis >= -1 && (shape == nil || len(shape) > 0 && (axis == -1 || axis == int64(len(shape)-1))), "expected last axis for ReduceMean at node %d", i)
		}
		noop := int64(0)
		if a.opset == 18 {
			noop = integer("noop_with_empty_axes", 0)
			if len(inputs) == 1 {
				args = append(args, "IntTensor{Shape:[]int{0}}")
			} else {
				types(1, 7)
				dims := inputs[1].shape
				check(dims == nil || len(dims) == 1 && (dims[0] < 0 || dims[0] == 1), "expected one ReduceMean axis at node %d", i)
				for t, v := range a.constants {
					if v.expr == inputs[1].expr {
						checkAxis(t.integer(0))
						break
					}
				}
			}
		} else {
			arity(1)
			if attrs["axes"] == nil {
				args = append(args, "IntTensor{Shape:[]int{0}}")
			} else {
				axes := attrs["axes"].Ints
				check(len(axes) == 1, "expected one ReduceMean axis at node %d", i)
				checkAxis(axes[0])
				args = append(args, axesAttr())
			}
		}
		keep := integer("keepdims", 1)
		check(kind(0) == 1 && (keep == 0 || keep == 1) && (noop == 0 || noop == 1), "unsupported ReduceMean type or attributes")
		shape = slices.Clone(inputs[0].shape)
		switch {
		case hasAxis:
			if shape != nil {
				check(len(shape) > 0, "cannot reduce a scalar along an axis at node %d", i)
				if keep == 1 {
					shape[len(shape)-1] = 1
				} else {
					shape = shape[:len(shape)-1]
				}
			}
		case noop == 1:
		case keep == 0:
			shape = []int{}
		default:
			for j := range shape {
				shape[j] = 1
			}
		}
		args = append(args, fmt.Sprint(keep == 1), fmt.Sprint(noop == 1))
		a.sources["axis"] = true
	case "SimplifiedLayerNormalization":
		types(1, 1)
		check(a.opset == 14 && attr("axis", 2).I == -1 && attr("stash_type", 2).I == 1, "unsupported SimplifiedLayerNormalization")
		eps := attr("epsilon", 1).F
		check(eps > 0 && !math.IsInf(float64(eps), 0), "invalid epsilon")
		shape = inputs[0].shape
		check(shape == nil || len(shape) > 0, "SimplifiedLayerNormalization rank")
		if scale := inputs[1].shape; scale != nil {
			check(len(scale) == 1, "SimplifiedLayerNormalization scale rank")
			if shape != nil {
				width := shape[len(shape)-1]
				check(width <= 0 || scale[0] <= 0 || width == scale[0], "SimplifiedLayerNormalization scale width")
			}
		}
		args = append(args, fmt.Sprint(eps))
	case "LayerNormalization":
		check(integer("stash_type", 1) == 1, "unsupported LayerNormalization stash_type")
		a.sources["broadcast"] = true
		if len(inputs) == 2 {
			types(1, 1)
			args = append(args, "Tensor{}")
		} else {
			types(1, 1, 1)
		}
		args = append(args, lastAxis(-1))
		eps := float32(1e-5)
		if attrs["epsilon"] != nil {
			eps = attr("epsilon", 1).F
		}
		check(eps > 0 && !math.IsInf(float64(eps), 0), "invalid epsilon")
		args = append(args, fmt.Sprint(eps))
	default:
		panic(invalid(fmt.Sprintf("unsupported operator %q at node %d", n.Op, i)))
	}
	check(len(attrs) == 0, "unsupported %s attributes", n.Op)
	a.sources[op] = true
	if override != "" {
		fn = override
	}
	if n.Op == "Split" || n.Op == "Slice" || n.Op == "Concat" {
		pool := "nil"
		if a.sources["release"] && k == 1 {
			pool = "&ws"
		}
		args = append([]string{pool}, args...)
	} else if a.sources["release"] && k == 1 && usesWorkspace(n.Op) {
		args = append(args, "&ws")
	}
	name := fmt.Sprintf("v%d", i)
	fmt.Fprintf(&a.code, "if err:=ctx.Err();err!=nil{return Output{},err}\n%s:=%s(%s)\n", name, fn, strings.Join(args, ","))
	for j, key := range n.Out {
		expr := name
		if n.Op == "Split" {
			expr += fmt.Sprintf("[%d]", j)
		}
		a.define(key, aotValue{expr, k, shape})
		if k == 1 {
			fmt.Fprintf(&a.code, "if err:=finite(%s);err!=nil{return Output{},err}\n", expr)
		}
	}
}

// Match MLAS rounding only for private normalization values that cannot reach a discrete or domain-sensitive operation.
func erfInputs(g *Graph) map[string]bool {
	uses := map[string]int{}
	divisions := map[string]int{}
	public := map[string]bool{}
	for _, v := range g.Outputs {
		public[v.Name] = true
	}
	constants := map[string]*Tensor{}
	for _, t := range g.Weights {
		constants[t.Name] = t
	}
	for _, n := range g.Nodes {
		if n.Op == "Div" && len(n.In) == 2 {
			divisions[n.In[0]]++
		}
		for _, k := range n.In {
			uses[k]++
		}
		if n.Op == "Constant" && len(n.Out) == 1 && len(n.Attr) == 1 {
			constants[n.Out[0]] = n.Attr[0].T
		}
	}
	sensitive := map[string]bool{}
	candidates := map[string]bool{}
	selected := map[string]bool{}
	for _, n := range slices.Backward(g.Nodes) {
		if n.Op == "Shape" {
			continue
		}
		if n.Op == "Div" && len(n.In) == 2 {
			sensitive[n.In[1]] = true
		}
		if n.Op == "BatchNormalization" && len(n.In) == 5 {
			sensitive[n.In[4]] = true
		}
		strict := n.Op == "Pow" || n.Op == "Sqrt" || n.Op == "Equal" || n.Op == "LessOrEqual" || n.Op == "Cast"
		for _, out := range n.Out {
			strict = strict || sensitive[out]
		}
		if strict {
			for _, k := range n.In {
				sensitive[k] = true
			}
			continue
		}
		if n.Op == "Erf" && len(n.In) == 1 && len(n.Out) == 1 && !public[n.Out[0]] {
			k := n.In[0]
			candidates[k] = uses[k] == 1 && !public[k]
		}
		if n.Op == "Div" && len(n.In) == 2 && len(n.Out) == 1 && candidates[n.Out[0]] && divisions[n.In[0]] == 1 {
			t := constants[n.In[1]]
			if t != nil && t.Kind == 1 && len(t.Dims) == 0 && t.float(0) == float32(math.Sqrt2) {
				selected[n.Out[0]] = true
			}
		}
	}
	return selected
}

func broadcastShape(a, b []int) []int {
	if a == nil || b == nil {
		return nil
	}
	if len(a) < len(b) {
		a, b = b, a
	}
	shape := slices.Clone(a)
	for j, y := range b {
		i := len(a) - len(b) + j
		x := a[i]
		switch {
		case x == y || y == 1:
		case x == 1:
			shape[i] = y
		case x > 0 && y > 0:
			panic(invalid("incompatible broadcast"))
		case x <= 0 && y <= 0:
			shape[i] = 0
		case y > 0:
			shape[i] = y
		}
	}
	return shape
}
