package compiler

import (
	"crypto/sha256"
	"embed"
	"encoding/binary"
	"fmt"
	"go/format"
	"maps"
	"math"
	"slices"
	"strings"
)

//go:embed _aot/*.go
var aotFiles embed.FS

type aotOptions struct{ disableFusion, disableElementwise bool }

func GenerateAOT(raw []byte, dir string, override *string) error {
	return generateAOT(raw, dir, override, aotOptions{})
}

func generateAOT(raw []byte, dir string, override *string, opts aotOptions) (err error) {
	pkg, err := packageName(dir, override)
	if err != nil {
		return err
	}
	_, root, err := importPath(dir)
	if err != nil {
		return err
	}
	m, err := Decode(raw)
	if err != nil {
		return err
	}
	defer func() {
		if v := recover(); v != nil {
			if msg, ok := v.(invalid); ok {
				err = fmt.Errorf("%s", msg)
			} else {
				panic(v)
			}
		}
	}()
	g := m.Graph
	check(g != nil && len(g.Sparse) == 0 && len(m.Functions) == 0 && len(g.Outputs) > 0, "expected a dense graph with outputs")
	a := aotGenerator{opset: aotOpset(m), values: map[string]aotValue{}, symbols: map[string]int{}, sources: map[string]bool{"base": true}}
	if a.opset == 14 {
		g, a.loops = rowLoops(g)
		g = cumSumAxes(g)
	}
	a.generate(g, opts)
	files := map[string][]byte{"weights.bin": a.data}
	if root == "" {
		files["go.mod"] = []byte("module model\n\ngo 1.27.0\n")
	}
	if a.sources["cos"] || a.sources["sin"] {
		a.sources["fused_arm64"] = true
		a.sources["angles_arm64"] = true
		a.sources["angles_default"] = true
		src, err := sources.ReadFile("_runtime/rope.go")
		if err != nil {
			return err
		}
		files["rope.go"] = []byte(strings.Replace(string(src), "package main", "package "+pkg, 1))
	}
	if a.sources["erf"] || a.sources["softmax"] {
		license, err := sources.ReadFile("_runtime/LICENSE-onnxruntime")
		if err != nil {
			return err
		}
		files["LICENSE-onnxruntime"] = license
		a.sources["exponential"] = true
	}
	for _, op := range []string{"finite", "add", "mul", "erf", "softmax", "layerNormalization", "divForErf"} {
		if op == "finite" || a.sources[op] {
			a.sources[op+"_amd64"] = true
			a.sources[op+"_default"] = true
		}
	}
	for _, op := range []string{"softmax", "layerNormalization"} {
		if a.sources[op] {
			a.sources["fused_arm64"] = true
			a.sources[op+"Order_arm64"] = true
			a.sources[op+"Order_default"] = true
		}
	}
	a.sources["finite_arm64"] = true
	if a.sources["erf"] {
		a.sources["erf_arm64"] = true
	}
	if a.sources["add"] || a.sources["mul"] {
		a.sources["flat_amd64"] = true
	}
	for name := range a.sources {
		src, err := aotFiles.ReadFile("_aot/" + name + ".go")
		if err != nil {
			return err
		}
		files[name+".go"] = []byte(strings.Replace(string(src), "package model", "package "+pkg, 1))
	}
	src := fmt.Sprintf("package %s\nimport (\"context\";\"fmt\")\nconst checksum=%q\n%s", pkg, fmt.Sprintf("%x", sha256.Sum256(a.data)), a.code.String())
	files["model.go"], err = format.Source([]byte(src))
	if err != nil {
		return err
	}
	if err := a.elementFiles(files, pkg); err != nil {
		return err
	}
	return publish(dir, files)
}

type aotValue struct {
	expr  string
	kind  int32
	shape []int
}
type aotGenerator struct {
	loops      map[*Node]rowLoop
	kernels    []elementKernel
	opset      int64
	normalized map[string]bool
	packed     map[string]bool
	values     map[string]aotValue
	symbols    map[string]int
	sources    map[string]bool
	code       strings.Builder
	data       []byte
	counts     [8]int
	constants  map[*Tensor]aotValue
}

func (a *aotGenerator) define(name string, v aotValue) {
	_, exists := a.values[name]
	check(name != "" && !exists, "empty or duplicate value %q", name)
	a.values[name] = v
}
func (a *aotGenerator) lookup(name string) aotValue {
	v, ok := a.values[name]
	check(ok, "missing input %q", name)
	return v
}
func (a *aotGenerator) shape(v *Value) []int {
	ds := dimensions(v)
	check(v.Type.Optional == nil, "unsupported optional %q", v.Name)
	shape := []int{}
	for i, d := range ds {
		var n int
		if size := v.Type.Tensor.Shape.Dims[i].Size; size != nil {
			check(*size <= math.MaxInt/4, "dimension too large for %q", v.Name)
			n = int(*size)
		} else {
			if a.symbols[d] == 0 {
				a.symbols[d] = -len(a.symbols) - 1
			}
			n = a.symbols[d]
		}
		shape = append(shape, n)
	}
	return shape
}
func (a *aotGenerator) fields(typ string, vs []*Value) []string {
	names := make([]string, len(vs))
	for i, v := range vs {
		check(!slices.Contains(names[:i], v.Name), "duplicate %s %q", typ, v.Name)
		names[i] = v.Name
	}
	fields := fieldNames(names)
	fmt.Fprintf(&a.code, "type %s struct{\n", typ)
	for i, f := range fields {
		v := vs[i]
		check(v.Type != nil && v.Type.Tensor != nil, "missing tensor type")
		fmt.Fprintf(&a.code, "%s %s\n", f, tensorName(v.Type.Tensor.Kind))
	}
	a.code.WriteString("}\n")
	return fields
}
func tensorName(k int32) string {
	switch k {
	case 1:
		return "Tensor"
	case 7:
		return "IntTensor"
	case 9:
		return "BoolTensor"
	}
	panic(invalid(fmt.Sprintf("unsupported tensor type %d", k)))
}

func scalarInt32Data(t *Tensor) bool {
	return len(t.Dims) == 0 && t.Location == 0 && len(t.External) == 0 &&
		len(t.Floats) == 0 && len(t.Ints) == 0 &&
		len(t.Strings) == 0 && len(t.Doubles) == 0 && len(t.Uints) == 0
}

func boolConstant(t *Tensor) aotValue {
	check(scalarInt32Data(t), "invalid BOOL constant")
	var bit int32
	switch {
	case len(t.Raw) == 1 && len(t.Int32s) == 0:
		bit = int32(t.Raw[0])
	case len(t.Raw) == 0 && len(t.Int32s) == 1:
		bit = t.Int32s[0]
	default:
		panic(invalid("invalid BOOL data"))
	}
	check(bit == 0 || bit == 1, "invalid BOOL value")
	return aotValue{fmt.Sprintf("BoolTensor{Shape:[]int{},Data:[]bool{%t}}", bit == 1), 9, []int{}}
}

func (a *aotGenerator) weights(g *Graph) {
	a.constants = map[*Tensor]aotValue{}
	var tensors []*Tensor
	tensors = append(tensors, g.Weights...)
	for _, n := range g.Nodes {
		for _, attr := range n.Attr {
			if attr.T == nil {
				continue
			}
			if a.opset == 14 && n.Domain == "" && n.Op == "Constant" && len(n.Attr) == 1 && attr.Name == "value" && attr.Kind == 4 && attr.T.Kind == 9 {
				a.constants[attr.T] = boolConstant(attr.T)
				continue
			}
			tensors = append(tensors, attr.T)
		}
	}
	var count int
	for _, t := range tensors {
		count += len(t.Raw)
	}
	a.data = make([]byte, 0, count)
	c := &a.code
	c.WriteString("func weights(data []float32,raw []byte)Program{var p Program\n")
	slices.SortStableFunc(tensors, func(a, b *Tensor) int { return int(a.Kind) - int(b.Kind) })
	floatCount := 0
	for _, t := range tensors {
		validateTensor(t)
		check(t.Kind == 1 || t.Kind == 7, "unsupported constant type")
		shape := []int{}
		size := 1
		for _, d := range t.Dims {
			shape = append(shape, int(d))
			size *= int(d)
		}
		start := len(a.data)
		if len(t.Raw) > 0 {
			a.data = append(a.data, t.Raw...)
		} else if t.Kind == 1 {
			for _, x := range t.Floats {
				a.data = binary.LittleEndian.AppendUint32(a.data, math.Float32bits(x))
			}
		} else {
			for _, x := range t.Ints {
				a.data = binary.LittleEndian.AppendUint64(a.data, uint64(x))
			}
		}
		field := "weights"
		if t.Kind == 1 {
			floatCount += size
			fmt.Fprintf(c, "p.weights=append(p.weights,Tensor{%#v,data[%d:%d]})\n", shape, start/4, start/4+size)
		} else {
			field = "ints"
			a.sources["integer"] = true
			fmt.Fprintf(c, "p.ints=append(p.ints,IntTensor{%#v,integers(raw[%d:%d])})\n", shape, start, len(a.data))
		}
		v := aotValue{fmt.Sprintf("p.%s[%d]", field, a.counts[t.Kind]), t.Kind, shape}
		a.counts[t.Kind]++
		a.constants[t] = v
	}
	a.packed = packedWeights(g)
	for _, t := range g.Weights {
		if a.packed[t.Name] {
			a.sources["product_amd64"] = true
			a.sources["product_arm64"] = true
			a.sources["product_default"] = true
			fmt.Fprintf(c, "pack(%s)\n", a.constants[t].expr)
		}
		a.define(t.Name, a.constants[t])
	}
	fmt.Fprintf(c, "return p}\nconst floatCount=%d\n", floatCount)
}
func (a *aotGenerator) generate(g *Graph, opts aotOptions) {
	inputs := a.fields("Input", g.Inputs)
	outputs := a.fields("Output", g.Outputs)
	a.weights(g)
	c := &a.code
	fmt.Fprintf(c, `
 func(p Program)Run(ctx context.Context,in Input)(result Output,err error){
 defer func(){if v:=recover();v!=nil{if msg,ok:=v.(invalid);ok{err=fmt.Errorf("%%s",msg)}else{panic(v)}}}()
 if len(p.weights)!=%d||len(p.ints)!=%d{return Output{},fmt.Errorf("unloaded model")}
 if err:=ctx.Err();err!=nil{return Output{},err}
 dims:=map[int]int{}
 `, a.counts[1], a.counts[7])
	for i, v := range g.Inputs {
		x := aotValue{"in." + inputs[i], v.Type.Tensor.Kind, a.shape(v)}
		a.define(v.Name, x)
		fmt.Fprintf(c, "if err:=validate(%s,%#v,dims);err!=nil{return Output{},err}\n", x.expr, x.shape)
	}
	a.normalized = erfInputs(g)
	prefix := c.String()
	values, sources := maps.Clone(a.values), maps.Clone(a.sources)
	a.emit(g, outputs, nil, nil)
	final := g
	var fused map[*Node]bool
	if !opts.disableFusion {
		final, fused = fuseLayerNorm(g, a.opset)
	}
	var plans map[int]elementPlan
	if !opts.disableElementwise {
		plans = a.planElements(final, fused)
	}
	if len(fused) == 0 && len(plans) == 0 {
		return
	}
	a.values, a.sources = values, sources
	c.Reset()
	c.WriteString(prefix)
	a.emit(final, outputs, fused, plans)
}

func (a *aotGenerator) emit(g *Graph, outputs []string, fused map[*Node]bool, plans map[int]elementPlan) {
	c := &a.code
	releases := bufferReleases(g)
	shapeOutputs := map[string]bool{}
	var calls map[*Node]string
	var selected map[*Node]bool
	if a.opset == 14 {
		calls = prefixCalls(g)
		if len(calls) > 0 {
			a.sources["prefix"] = true
		}
		selected = selectedIDs(g, a.loops, calls)
		if len(selected) > 0 {
			a.sources["loopIDs"] = true
		}
	}
	for i := 0; i < len(g.Nodes); i++ {
		n := g.Nodes[i]
		if plan, ok := plans[i]; ok {
			a.emitElements(plan, g.Nodes, releases, shapeOutputs)
			i = plan.end
			continue
		}
		if fused[n] {
			a.emitLayerNorm(i, n)
		} else if loop, ok := a.loops[n]; ok {
			a.emitRowLoop(i, n, loop, selected[n])
		} else {
			a.node(i, n, shapeOutputs, calls[n])
			if n.Op == "Shape" {
				shapeOutputs[n.Out[0]] = true
			}
		}
		a.release(releases[i])
	}
	c.WriteString("if err:=ctx.Err();err!=nil{return Output{},err}\nvar out Output\n")
	needed := map[string]bool{}
	for i, v := range g.Outputs {
		x := a.lookup(v.Name)
		shape := a.shape(v)
		check(x.kind == v.Type.Tensor.Kind, "output type mismatch %q", v.Name)
		if x.shape != nil {
			check(len(x.shape) == len(shape), "output rank mismatch %q", v.Name)
			for j, d := range shape {
				check(d < 0 || x.shape[j] <= 0 || d == x.shape[j], "output shape mismatch %q", v.Name)
			}
		}
		fmt.Fprintf(c, "if err:=validate(%s,%#v,dims);err!=nil{return Output{},err}\nout.%s=output(%s)\n", x.expr, shape, outputs[i], x.expr)
		needed[v.Name] = true
	}
	if len(fused) == 0 {
		for i, n := range slices.Backward(g.Nodes) {
			check(slices.ContainsFunc(n.Out, func(k string) bool { return needed[k] }), "unreachable node %d", i)
			for _, k := range n.In {
				needed[k] = true
			}
		}
	}
	c.WriteString("return out,nil}\n")
}

func packedWeights(g *Graph) map[string]bool {
	eligible := map[string]bool{}
	for _, n := range g.Nodes {
		if n.Op == "MatMul" && len(n.In) == 2 {
			eligible[n.In[1]] = true
		}
	}
	for _, n := range g.Nodes {
		for j, k := range n.In {
			if n.Op != "MatMul" || j != 1 {
				delete(eligible, k)
			}
		}
	}
	for _, v := range g.Outputs {
		delete(eligible, v.Name)
	}
	packed := map[string]bool{}
	for _, w := range g.Weights {
		if eligible[w.Name] && w.Kind == 1 && len(w.Dims) == 2 && w.Dims[0]%256 == 0 && w.Dims[1]%48 == 0 {
			packed[w.Name] = true
		}
	}
	return packed
}
