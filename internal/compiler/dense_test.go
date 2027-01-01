package compiler

import (
	"math"
	"slices"
	"testing"

	"github.com/kitagry/onnx2go/internal/compiler/matrix"
)

func denseModel() *Model {
	x, y := value("x", "batch"), value("y", "batch")
	two, three := int64(2), int64(3)
	x.Type.Tensor.Shape.Dims = append(x.Type.Tensor.Shape.Dims, &Dim{Size: &two})
	y.Type.Tensor.Shape.Dims = append(y.Type.Tensor.Shape.Dims, &Dim{Size: &three})
	gemm := node("Gemm", "scores", "x", "w", "bias")
	gemm.Attr = []*Attribute{{Name: "transB", Kind: 2, I: 1}, {Name: "alpha", Kind: 1, F: 1}, {Name: "beta", Kind: 1, F: 1}}
	soft := node("Softmax", "y", "scores")
	soft.Attr = []*Attribute{{Name: "axis", Kind: 2, I: 1}}
	return &Model{Sets: []*Set{{Version: 17}}, Graph: &Graph{
		Inputs: []*Value{x}, Outputs: []*Value{y},
		Weights: []*Tensor{{Name: "w", Kind: 1, Dims: []int64{3, 2}, Floats: []float32{1, 0, 0, 1, 1, 1}}, {Name: "bias", Kind: 1, Dims: []int64{3}, Floats: []float32{1, 0, -1}}},
		Nodes:   []*Node{gemm, soft}}}
}

func TestDenseClassifier(t *testing.T) {
	for _, version := range []int64{11, 13, 18} {
		m := denseModel()
		m.Sets[0].Version = version
		if version == 11 {
			m.Graph.Nodes[1].Attr = nil
		}
		if version == 13 {
			m.Graph.Nodes[1].Attr[0].I = -1
		}
		for _, optimize := range []bool{false, true} {
			p, err := Analyze(m)
			if err != nil {
				t.Fatal(err)
			}
			program, err := Lower(p, optimize)
			if err != nil {
				t.Fatal(err)
			}
			out, err := program.RunMap(map[string]matrix.Tensor{"x": {Rows: 2, Cols: 2, Data: []float32{1, 2, 1000, -1000}}})
			if err != nil {
				t.Fatal(err)
			}
			if got := out["y"]; got.Rows != 2 || got.Cols != 3 || !slices.Equal(got.Data, []float32{1.0 / 3, 1.0 / 3, 1.0 / 3, 1, 0, 0}) {
				t.Fatal(got)
			}
		}
	}
}
func TestDenseInvalid(t *testing.T) {
	for name, change := range map[string]func(*Graph){
		"wrong type":     func(g *Graph) { g.Inputs[0].Type.Tensor.Kind = 6 },
		"bias":           func(g *Graph) { g.Weights[1].Dims = []int64{3, 1} },
		"transpose":      func(g *Graph) { g.Nodes[0].Attr[0].I = 2 },
		"scale":          func(g *Graph) { g.Nodes[0].Attr[1].F = 2 },
		"nonfinite":      func(g *Graph) { g.Nodes[0].Attr[2].F = float32(math.NaN()) },
		"duplicate":      func(g *Graph) { g.Nodes[0].Attr[1] = g.Nodes[0].Attr[0] },
		"arity":          func(g *Graph) { g.Nodes[0].In = []string{"x"} },
		"axis":           func(g *Graph) { g.Nodes[1].Attr[0].I = 0 },
		"attribute type": func(g *Graph) { g.Nodes[1].Attr[0].Kind = 1 },
		"domain":         func(g *Graph) { g.Nodes[0].Domain = "custom" },
	} {
		m := denseModel()
		change(m.Graph)
		if _, err := Analyze(m); err == nil {
			t.Errorf("accepted %s", name)
		}
	}
}

func TestRowSoftmax(t *testing.T) {
	m := example()
	m.Graph.Nodes = []*Node{node("Softmax", "z", "x")}
	p, err := Analyze(m)
	if err != nil {
		t.Fatal(err)
	}
	program, err := Lower(p, true)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct{ input, want []float32 }{
		{[]float32{-1000}, []float32{1}},
		{[]float32{-1000, -999}, []float32{0.26894143, 0.7310586}},
	} {
		out, err := program.RunMap(map[string]matrix.Tensor{"x": {Rows: 1, Cols: len(tc.input), Data: tc.input}})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out["z"].Data, tc.want) {
			t.Fatal(out)
		}
	}
}

func TestGemmDefaults(t *testing.T) {
	m := denseModel()
	g := m.Graph
	g.Nodes = []*Node{node("Gemm", "y", "x", "w")}
	g.Weights = g.Weights[:1]
	g.Weights[0].Dims = []int64{2, 3}
	p, err := Analyze(m)
	if err != nil {
		t.Fatal(err)
	}
	program, err := Lower(p, true)
	if err != nil {
		t.Fatal(err)
	}
	out, err := program.RunMap(map[string]matrix.Tensor{"x": {Rows: 1, Cols: 2, Data: []float32{2, 3}}})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(out["y"].Data, []float32{5, 3, 3}) {
		t.Fatal(out)
	}
}

func TestSharedTransposedWeight(t *testing.T) {
	m := denseModel()
	g := m.Graph
	other := node("Gemm", "w.0", "x", "w", "")
	other.Attr = g.Nodes[0].Attr
	g.Nodes = append(g.Nodes, other)
	g.Outputs = append(g.Outputs, &Value{Name: "w.0", Type: g.Outputs[0].Type})
	p, err := Analyze(m)
	if err != nil {
		t.Fatal(err)
	}
	program, err := Lower(p, true)
	if err != nil {
		t.Fatal(err)
	}
	out, err := program.RunMap(map[string]matrix.Tensor{"x": {Rows: 1, Cols: 2, Data: []float32{2, 3}}})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(out["w.0"].Data, []float32{2, 3, 5}) {
		t.Fatal(out)
	}
	if len(program.Constants) != 2 {
		t.Fatalf("expected one weight and bias, got %d constants", len(program.Constants))
	}
}

func TestGemmBiasInput(t *testing.T) {
	m := denseModel()
	g := m.Graph
	g.Weights = g.Weights[:1]
	bias := value("bias")
	one, three := int64(1), int64(3)
	bias.Type.Tensor.Shape.Dims = []*Dim{{Size: &three}}
	g.Inputs = append(g.Inputs, bias)
	if _, err := Analyze(m); err == nil {
		t.Fatal("accepted rank-one bias input")
	}
	bias.Type.Tensor.Shape.Dims = []*Dim{{Size: &one}, {Size: &three}}
	if _, err := Analyze(m); err != nil {
		t.Fatal(err)
	}
}
