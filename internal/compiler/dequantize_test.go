package compiler

import (
	"slices"
	"testing"
)

func quantizedMatrix() *Model {
	two := int64(2)
	out := value("y")
	out.Type.Tensor.Shape.Dims = []*Dim{{Size: &two}, {Size: &two}}
	return &Model{Sets: []*Set{{Version: 13}}, Graph: &Graph{
		Outputs: []*Value{out},
		Weights: []*Tensor{
			{Name: "x", Kind: 3, Dims: []int64{2, 2}, Raw: []byte{128, 127, 1, 255}},
			{Name: "s", Kind: 1, Dims: []int64{2}, Floats: []float32{0.5, 2}},
			{Name: "z", Kind: 3, Dims: []int64{2}, Raw: []byte{127, 128}},
		},
		Nodes: []*Node{node("DequantizeLinear", "y", "x", "s", "z")},
	}}
}

func TestDequantizeLinear(t *testing.T) {
	for _, tc := range []struct {
		axis *Attribute
		want []float32
	}{
		{nil, []float32{-127.5, 510, -63, 254}},
		{&Attribute{Name: "axis", Kind: 2, I: -2}, []float32{-127.5, 0, 258, 254}},
	} {
		m := quantizedMatrix()
		if tc.axis != nil {
			m.Graph.Nodes[0].Attr = []*Attribute{tc.axis}
		}
		p, err := Analyze(m)
		if err != nil {
			t.Fatal(err)
		}
		if len(p.Nodes) != 0 || len(p.Constants) != 1 || !slices.Equal(p.Constants["y"].Floats, tc.want) {
			t.Fatal(p)
		}
	}
	m := quantizedMatrix()
	m.Sets[0].Version = 11
	m.Graph.Weights[1] = &Tensor{Name: "s", Kind: 1, Floats: []float32{2}}
	m.Graph.Nodes[0].In = []string{"x", "s"}
	m.Graph.Weights = m.Graph.Weights[:2]
	p, err := Analyze(m)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(p.Constants["y"].Floats, []float32{-256, 254, 2, -2}) {
		t.Fatal(p)
	}
}

func TestInvalidDequantize(t *testing.T) {
	for name, change := range map[string]func(*Model){
		"axis":   func(m *Model) { m.Graph.Nodes[0].Attr = []*Attribute{{Name: "axis", Kind: 2, I: 2}} },
		"opset":  func(m *Model) { m.Sets[0].Version = 12 },
		"short":  func(m *Model) { m.Graph.Weights[0].Raw = []byte{1} },
		"scale":  func(m *Model) { m.Graph.Weights[1].Floats[0] = 0 },
		"shape":  func(m *Model) { m.Graph.Weights[2].Dims = []int64{1, 2} },
		"domain": func(m *Model) { m.Graph.Nodes[0].Domain = "custom" },
		"direct": func(m *Model) {
			m.Graph.Nodes = append(m.Graph.Nodes, node("Add", "a", "x", "y"))
			m.Graph.Outputs[0].Name = "a"
		},
	} {
		m := quantizedMatrix()
		change(m)
		if _, err := Analyze(m); err == nil {
			t.Error(name)
		}
	}
}

func TestSharedScale(t *testing.T) {
	m := quantizedMatrix()
	g := m.Graph
	g.Weights[2].Raw = nil
	g.Weights[2].Int32s = []int32{127, -128}
	g.Nodes = append([]*Node{node("Add", "out", "y", "s")}, g.Nodes...)
	g.Outputs[0].Name = "out"
	p, err := Analyze(m)
	if err != nil {
		t.Fatal(err)
	}
	prog, err := Lower(p, true)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(prog.Constants["out"].Data, []float32{-127, 512, -62.5, 256}) {
		t.Fatal(prog)
	}
	g.Weights[2].Int32s[0] = 128
	if _, err := Analyze(m); err == nil {
		t.Fatal("out of range zero point")
	}
}

func TestOmittedZeroPoint(t *testing.T) {
	m := quantizedMatrix()
	m.Graph.Weights = m.Graph.Weights[:2]
	for _, in := range [][]string{{"x", "s"}, {"x", "s", ""}} {
		m.Graph.Nodes[0].In = in
		p, err := Analyze(m)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(p.Constants["y"].Floats, []float32{-64, 254, 0.5, -2}) {
			t.Fatal(p)
		}
	}
}
