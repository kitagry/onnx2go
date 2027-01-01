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

func TestExternalConstant(t *testing.T) {
	m := example()
	n := node("Constant", "w")
	n.Attr = []*Attribute{{Name: "value", Kind: 4, T: &Tensor{Name: "weights", External: [][]byte{{}}}}}
	m.Graph.Nodes = append(m.Graph.Nodes, n)
	if _, err := Analyze(m); err == nil || !strings.Contains(err.Error(), `external tensor "weights"`) {
		t.Fatalf("external Constant: %v", err)
	}
}

func TestEncoders(t *testing.T) {
	for _, key := range []string{"MODEL", "E5_MODEL"} {
		t.Run(key, func(t *testing.T) { testEncoder(t, key) })
	}
}

func testEncoder(t *testing.T, key string) {
	path := os.Getenv(key)
	if path == "" {
		t.Skip("set " + key)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	m, err := Decode(data)
	if err != nil {
		t.Fatal(err)
	}
	nodes := slices.Clone(m.Graph.Nodes)
	slices.Reverse(m.Graph.Nodes)
	p, err := Analyze(m)
	if err != nil {
		t.Fatal(err)
	}
	enc := p.Encoder
	if enc == nil || enc.Search != (key == "E5_MODEL") || enc.MiniLM {
		t.Fatal("unexpected encoder")
	}
	op := nodes[4].Op
	nodes[4].Op = "Unsupported"
	if _, err := Analyze(m); err == nil {
		t.Error("accepted unsupported operator")
	}
	nodes[4].Op = op
	for _, n := range nodes {
		if n.Op == "Softmax" {
			axis := n.Attr[0].I
			n.Attr[0].I = 0
			if _, err := Analyze(m); err == nil {
				t.Error("accepted invalid softmax axis")
			}
			n.Attr[0].I = axis
			break
		}
	}
	width, count := 256, 10
	if enc.Search {
		width, count = 384, 12
	}
	if len(enc.Layers) != count {
		t.Fatalf("got %d layers, want %d", len(enc.Layers), count)
	}
	checkShape := func(name string, rows, cols int) {
		t.Helper()
		if got := p.Constants[name].Dims; !slices.Equal(got, []int64{int64(rows), int64(cols)}) {
			t.Errorf("%s shape %v, want [%d %d]", name, got, rows, cols)
		}
	}
	checkShape(enc.Layers[count-1].Out[0], 4*width, width)
	if enc.Search {
		checkShape(enc.Layers[0].In[0], width, 4*width)
		testE5Edges(t, m, nodes, enc)
		return
	}
	for i, l := range enc.Layers {
		if l.Local != (i%3 != 0) {
			t.Errorf("layer %d local = %v", i, l.Local)
		}
	}
	qkv := enc.Layers[0].QKV
	if len(qkv[0]) != 1 || qkv[1] != nil || qkv[2] != nil {
		t.Fatalf("unexpected fused QKV: %v", qkv)
	}
	checkShape(qkv[0][0], width, 3*width)
}

func testE5Edges(t *testing.T, m *Model, nodes []*Node, enc *Encoder) {
	for i, index := range []int{15, 16, 18} {
		if enc.Fields[i] != nodes[index].In[0] {
			t.Errorf("wrong embedding %d: %s", i, enc.Fields[i])
		}
	}
	for i, index := range []int{31, 33, 47} {
		want := []string{nodes[index].In[1], nodes[index+1].In[0]}
		if got := enc.Layers[0].QKV[i]; !slices.Equal(got, want) {
			t.Errorf("projection %d: got %v, want %v", i, got, want)
		}
	}
	for _, tc := range []struct {
		name        string
		node, input int
		value       string
	}{
		{"residual", 96, 1, nodes[32].Out[0]},
		{"projection shape", 31, 1, nodes[108].In[1]},
		{"head shape", 45, 2, nodes[45].In[3]},
		{"disconnected query", 76, 0, nodes[76].In[1]},
		{"duplicate embedding role", 16, 1, "input_ids"},
		{"duplicate table", 16, 0, nodes[15].In[0]},
		{"mask indices", 18, 1, "attention_mask"},
		{"unsliced indices", 18, 1, nodes[11].Out[0]},
		{"position table", 14, 0, nodes[16].In[0]},
		{"position end", 14, 2, nodes[12].Out[0]},
		{"position length", 7, 0, "attention_mask"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			in := nodes[tc.node].In
			old := in[tc.input]
			in[tc.input] = tc.value
			defer func() { in[tc.input] = old }()
			if _, err := Analyze(m); err == nil {
				t.Error("accepted invalid edge")
			}
		})
	}
	nodes[15].In[1], nodes[16].In[1] = nodes[16].In[1], nodes[15].In[1]
	if _, err := Analyze(m); err == nil {
		t.Error("accepted swapped embedding indices")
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
