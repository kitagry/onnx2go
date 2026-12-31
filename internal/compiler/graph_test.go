package compiler

import (
	"github.com/kitagry/onnx2go/internal/compiler/matrix"
	"os"
	"slices"
	"strings"
	"testing"
)

func value(name string, dims ...string) *Value {
	s := &Shape{}
	for _, d := range dims {
		s.Dims = append(s.Dims, &Dim{Symbol: d})
	}
	return &Value{Name: name, Type: &Type{Tensor: &TensorType{Kind: 1, Shape: s}}}
}
func node(op, out string, in ...string) *Node { return &Node{Op: op, In: in, Out: []string{out}} }
func example() *Model {
	return &Model{Sets: []*Set{{Version: 13}}, Graph: &Graph{Inputs: []*Value{value("x", "B", "N")}, Outputs: []*Value{value("z", "B", "N")}, Nodes: []*Node{node("Relu", "a", "x"), node("Mul", "b", "x", "x"), node("Add", "z", "a", "b")}}}
}
func TestInference(t *testing.T) {
	m := example()
	for range 2 {
		p, e := Analyze(m)
		if e != nil {
			t.Fatal(e)
		}
		if !slices.Equal(p.Shapes["z"], []string{"B", "N"}) {
			t.Fatal(p.Shapes)
		}
		m.Graph.Nodes[0], m.Graph.Nodes[1] = m.Graph.Nodes[1], m.Graph.Nodes[0]
	}
	for reason, change := range map[string]func(*Graph){
		"Unknown":   func(g *Graph) { g.Nodes[0].Op = "Unknown" },
		"cycle":     func(g *Graph) { g.Nodes[0].In[0] = "z" },
		"duplicate": func(g *Graph) { g.Nodes[0].Out[0] = "b" },
		"shape":     func(g *Graph) { g.Outputs[0] = value("z", "B", "M") },
		"dimension": func(g *Graph) { g.Inputs[0] = value("x", "", "N") },
		"external":  func(g *Graph) { g.Weights = []*Tensor{{Name: "w", Location: 1}} },
	} {
		m = example()
		change(m.Graph)
		if _, e := Analyze(m); e == nil || !strings.Contains(e.Error(), reason) {
			t.Errorf("%s: %v", reason, e)
		}
	}
}

func TestEncoders(t *testing.T) {
	for _, key := range []string{"MODEL", "E5_MODEL"} {
		path := os.Getenv(key)
		if path == "" {
			t.Skip("set MODEL and E5_MODEL")
		}
		data, e := os.ReadFile(path)
		if e != nil {
			t.Fatal(e)
		}
		m, e := Decode(data)
		if e != nil {
			t.Fatal(e)
		}
		slices.Reverse(m.Graph.Nodes)
		p, e := Analyze(m)
		if e != nil {
			t.Fatal(e)
		}
		if p.Encoder == nil || p.Encoder.Search != (key == "E5_MODEL") {
			t.Fatal(key)
		}
		for _, n := range m.Graph.Nodes {
			if n.Op == "Softmax" {
				n.Attr[0].I = 0
				break
			}
		}
		if _, e = Analyze(m); e == nil {
			t.Fatal("invalid softmax")
		}
	}
}

func TestOptimize(t *testing.T) {
	m := example()
	g := m.Graph
	g.Weights = []*Tensor{{Name: "c", Kind: 1, Dims: []int64{2}, Floats: []float32{1, 2}}}
	g.Inputs[0].Type.Tensor.Shape.Dims[1] = &Dim{Size: new(int64(2))}
	g.Outputs[0].Type.Tensor.Shape.Dims[1] = &Dim{Size: new(int64(2))}
	g.Nodes = append(g.Nodes, node("Add", "bias", "c", "c"), node("Add", "biased", "z", "bias"), node("Relu", "y", "biased"))
	g.Outputs[0].Name = "y"
	g.Outputs = append(g.Outputs, value("a", "B", "N"))
	g.Outputs[1].Type.Tensor.Shape.Dims[1] = &Dim{Size: new(int64(2))}
	p, e := Analyze(m)
	if e != nil {
		t.Fatal(e)
	}
	for _, opt := range []bool{false, true} {
		prog, e := Lower(p, opt)
		if e != nil {
			t.Fatal(e)
		}
		if opt && (len(prog.Steps) != 4 || prog.Slots >= 4 || !prog.Steps[3].Relu) {
			t.Fatal(prog)
		}
		for _, rows := range []int{1, 3} {
			inputs := map[string]matrix.Tensor{"x": {Rows: rows, Cols: 2, Data: slices.Repeat([]float32{-2, 3}, rows)}}
			out, e := prog.RunMap(inputs)
			if e != nil || !slices.Equal(out["a"].Data, slices.Repeat([]float32{0, 3}, rows)) || !slices.Equal(out["y"].Data, slices.Repeat([]float32{6, 16}, rows)) {
				t.Fatal(out, e)
			}
		}
		if _, e = prog.RunMap(map[string]matrix.Tensor{"x": {Rows: 1, Cols: 1, Data: []float32{1}}}); e == nil {
			t.Fatal("wrong columns")
		}
	}
}

func TestDynamicMatMul(t *testing.T) {
	m := example()
	m.Graph.Inputs = []*Value{value("x", "M", "K"), value("y", "K", "N")}
	m.Graph.Nodes = []*Node{node("MatMul", "z", "x", "y")}
	m.Graph.Outputs = []*Value{value("z", "M", "N")}
	p, err := Analyze(m)
	if err != nil {
		t.Fatal(err)
	}
	prog, err := Lower(p, true)
	if err != nil {
		t.Fatal(err)
	}
	inputs := map[string]matrix.Tensor{"x": {Rows: 1, Cols: 2, Data: []float32{1, 2}}, "y": {Rows: 1, Cols: 1, Data: []float32{1}}}
	if _, err = prog.RunMap(inputs); err == nil {
		t.Fatal("inconsistent K")
	}
	inputs["y"] = matrix.Tensor{Rows: 2, Cols: 1, Data: []float32{2, 3}}
	got, err := prog.RunMap(inputs)
	if err != nil || got["z"].Data[0] != 8 {
		t.Fatal(got, err)
	}
	m.Graph.Inputs[0] = value("x", "-1", "K")
	m.Graph.Outputs[0] = value("z", "-1", "N")
	if _, err = Analyze(m); err == nil {
		t.Fatal("invalid numeric symbol")
	}
}

func TestConstantBranch(t *testing.T) {
	m := example()
	m.Graph.Nodes = []*Node{node("Mul", "product", "x", "x"), node("Relu", "y", "product"), node("Add", "z", "product", "y")}
	p, err := Analyze(m)
	if err != nil {
		t.Fatal(err)
	}
	prog, err := Lower(p, true)
	if err != nil || len(prog.Steps) != 3 {
		t.Fatal(prog, err)
	}
	m.Graph.Nodes = []*Node{{Op: "Constant", Out: []string{"w"}, Attr: []*Attribute{{Name: "value", Kind: 4, T: &Tensor{Kind: 1, Dims: []int64{1, 1}, Floats: []float32{-1}}}}}, node("Relu", "z", "w")}
	m.Graph.Inputs = nil
	m.Graph.Outputs[0].Type.Tensor.Shape.Dims = []*Dim{{Size: new(int64(1))}, {Size: new(int64(1))}}
	p, err = Analyze(m)
	if err != nil {
		t.Fatal(err)
	}
	prog, err = Lower(p, true)
	if err != nil || len(prog.Steps) != 0 {
		t.Fatal(prog, err)
	}
	out, err := prog.RunMap(nil)
	if err != nil || out["z"].Data[0] != 0 {
		t.Fatal(out, err)
	}
	out["z"].Data[0] = 5
	out, err = prog.RunMap(nil)
	if err != nil || out["z"].Data[0] != 0 {
		t.Fatal("aliased constant", out, err)
	}
}

func TestVectorOutput(t *testing.T) {
	m := example()
	m.Graph.Inputs = nil
	m.Graph.Weights = []*Tensor{{Name: "bias", Kind: 1, Dims: []int64{3}, Floats: []float32{1, 2, 3}}}
	m.Graph.Nodes = []*Node{node("Relu", "z", "bias")}
	m.Graph.Outputs[0].Type.Tensor.Shape.Dims = []*Dim{{Size: new(int64(3))}}
	if _, err := Analyze(m); err == nil {
		t.Fatal("expected matrix output")
	}
}
