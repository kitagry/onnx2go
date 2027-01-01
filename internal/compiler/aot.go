package compiler

import (
	"crypto/sha256"
	"embed"
	"encoding/binary"
	"fmt"
	"go/format"
	"math"
	"slices"
	"strings"
)

//go:embed _aot/*.go
var aotFiles embed.FS

func GenerateAOT(raw []byte, dir string, override *string) (err error) {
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
	check(len(m.Sets) == 1 && m.Sets[0].Domain == "" && m.Sets[0].Version == 18, "expected default opset 18")
	a := aotGenerator{values: map[string]aotValue{}, symbols: map[string]int{}, sources: map[string]bool{"base": true}}
	a.generate(g)
	files := map[string][]byte{"weights.bin": a.data}
	if root == "" {
		files["go.mod"] = []byte("module model\n\ngo 1.27.0\n")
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
	return publish(dir, files)
}

type aotValue struct {
	expr  string
	shape []int
}
type aotGenerator struct {
	values  map[string]aotValue
	symbols map[string]int
	sources map[string]bool
	code    strings.Builder
	data    []byte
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
	check(v.Type.Optional == nil && v.Type.Tensor.Kind == 1 && len(ds) == 2, "expected FP32 matrix %q", v.Name)
	var shape []int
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
	for _, f := range fields {
		fmt.Fprintf(&a.code, "%s Tensor\n", f)
	}
	a.code.WriteString("}\n")
	return fields
}
func (a *aotGenerator) generate(g *Graph) {
	inputs := a.fields("Input", g.Inputs)
	outputs := a.fields("Output", g.Outputs)
	c := &a.code
	c.WriteString("func weights(data []float32)Program{return Program{[]Tensor{\n")
	for i, t := range g.Weights {
		validateTensor(t)
		check(t.Kind == 1 && len(t.Dims) >= 1 && len(t.Dims) <= 2, "unsupported weight %q", t.Name)
		var shape []int
		size := 1
		for _, d := range t.Dims {
			shape = append(shape, int(d))
			size *= int(d)
		}
		start := len(a.data) / 4
		for j := range size {
			a.data = binary.LittleEndian.AppendUint32(a.data, math.Float32bits(t.float(j)))
		}
		fmt.Fprintf(c, "{%#v,data[%d:%d]},\n", shape, start, start+size)
		a.define(t.Name, aotValue{fmt.Sprintf("p.weights[%d]", i), shape})
	}
	fmt.Fprintf(c, `}}}
 func(p Program)Run(ctx context.Context,in Input)(Output,error){
 if len(p.weights)!=%d{return Output{},fmt.Errorf("unloaded model")}
 if err:=ctx.Err();err!=nil{return Output{},err}
 dims:=map[int]int{}
 `, len(g.Weights))
	for i, v := range g.Inputs {
		x := aotValue{"in." + inputs[i], a.shape(v)}
		a.define(v.Name, x)
		fmt.Fprintf(c, "if err:=validate(%s,%#v,dims);err!=nil{return Output{},err}\n", x.expr, x.shape)
	}
	for i, n := range g.Nodes {
		a.node(i, n)
	}
	c.WriteString("if err:=ctx.Err();err!=nil{return Output{},err}\nvar out Output\n")
	for i, v := range g.Outputs {
		x := a.lookup(v.Name)
		shape := a.shape(v)
		check(slices.Equal(x.shape, shape), "output shape mismatch %q", v.Name)
		fmt.Fprintf(c, "if err:=validate(%s,%#v,dims);err!=nil{return Output{},err}\nout.%s=output(%s)\n", x.expr, shape, outputs[i], x.expr)
	}
	needed := map[string]bool{}
	for _, v := range g.Outputs {
		needed[v.Name] = true
	}
	for i, n := range slices.Backward(g.Nodes) {
		check(slices.ContainsFunc(n.Out, func(k string) bool { return needed[k] }), "unreachable node %d", i)
		for _, k := range n.In {
			needed[k] = true
		}
	}
	c.WriteString("return out,nil}\n")
}
func (a *aotGenerator) node(i int, n *Node) {
	check(n.Domain == "" && len(n.Out) == 1 && len(n.Attr) == 0, "unsupported node %d %s", i, n.Op)
	arity := map[string]int{"MatMul": 2, "Add": 2, "Relu": 1}[n.Op]
	check(arity != 0 && len(n.In) == arity, "unsupported operator or arity at node %d %s", i, n.Op)
	var args []string
	for _, k := range n.In {
		args = append(args, a.lookup(k).expr)
	}
	shape := a.lookup(n.In[0]).shape
	switch n.Op {
	case "MatMul":
		b := a.lookup(n.In[1]).shape
		check(len(shape) == 2 && len(b) == 2 && shape[1] == b[0], "MatMul shape mismatch at node %d", i)
		shape = []int{shape[0], b[1]}
	case "Add":
		b := a.lookup(n.In[1]).shape
		if len(shape) < len(b) || len(shape) == 2 && shape[0] == 1 && len(b) == 2 {
			shape, b = b, shape
		}
		check(len(shape) == 2 && (slices.Equal(shape, b) || slices.Equal(shape[1:], b) || len(b) == 2 && b[0] == 1 && b[1] == shape[1]), "Add shape mismatch at node %d", i)
	}
	op := strings.ToLower(n.Op[:1]) + n.Op[1:]
	a.sources[op] = true
	name := fmt.Sprintf("v%d", i)
	a.define(n.Out[0], aotValue{name, shape})
	fmt.Fprintf(&a.code, "if err:=ctx.Err();err!=nil{return Output{},err}\n%s,err:=%s(%s)\nif err!=nil{return Output{},err}\nif err:=finite(%s);err!=nil{return Output{},err}\n", name, op, strings.Join(args, ","), name)
}
