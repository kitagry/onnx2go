package compiler

import (
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/gogo/protobuf/proto"
)

func decomposedNorm() *Graph {
	mean := func(out, in string) *Node {
		n := node("ReduceMean", out, in)
		n.Attr = []*Attribute{{Name: "axes", Kind: 7, Ints: []int64{-1}}}
		return n
	}
	constant := func(out string, f float32) *Node {
		n := node("Constant", out)
		n.Attr = []*Attribute{{Name: "value", Kind: 4, T: &Tensor{Kind: 1, Floats: []float32{f}}}}
		return n
	}
	return &Graph{
		Inputs:  []*Value{value("x", "B", "D")},
		Outputs: []*Value{value("y", "B", "W")},
		Weights: []*Tensor{
			{Name: "s", Kind: 1, Dims: []int64{3}, Floats: []float32{1, 2, 3}},
			{Name: "b", Kind: 1, Dims: []int64{3}, Floats: []float32{4, 5, 6}},
		},
		Nodes: []*Node{
			mean("m", "x"),
			node("Sub", "d", "x", "m"),
			constant("p", 2),
			node("Pow", "q", "d", "p"),
			mean("v", "q"),
			constant("e", 1e-12),
			node("Add", "t", "v", "e"),
			node("Sqrt", "r", "t"),
			node("Div", "z", "d", "r"),
			node("Mul", "w", "z", "s"),
			node("Add", "y", "w", "b"),
		},
	}
}

func TestFuseLayerNorm(t *testing.T) {
	for _, version := range []int64{11, 14, 18} {
		g := decomposedNorm()
		g.Nodes = append(g.Nodes, node("Neg", "other", "y"))
		g.Outputs = append(g.Outputs, value("other", "B", "W"))
		got, fused := fuseLayerNorm(g, version)
		if version == 18 {
			if len(fused) != 0 {
				t.Fatal("unexpected fusion for opset 18")
			}
			continue
		}
		if len(fused) != 1 || len(got.Nodes) != 4 || !fused[got.Nodes[2]] || !slices.Equal(got.Nodes[2].In, []string{"x", "s", "b", "e"}) || got.Nodes[2].Out[0] != "y" || len(g.Nodes) != 12 {
			t.Fatalf("opset %d: %v", version, got.Nodes)
		}
	}
}

func TestSkipLayerNorm(t *testing.T) {
	for name, change := range map[string]func(*Graph){
		"axis":        func(g *Graph) { g.Nodes[0].Attr[0].Ints[0] = 0 },
		"all":         func(g *Graph) { g.Nodes[4].Attr = nil },
		"keep":        func(g *Graph) { g.Nodes[4].Attr = append(g.Nodes[4].Attr, &Attribute{Name: "keepdims", Kind: 2}) },
		"exponent":    func(g *Graph) { g.Nodes[2].Attr[0].T.Floats[0] = 3 },
		"epsilon":     func(g *Graph) { g.Nodes[5].Attr[0].T.Floats[0] = 0 },
		"infinite":    func(g *Graph) { g.Nodes[5].Attr[0].T.Floats[0] = float32(math.Inf(1)) },
		"vector":      func(g *Graph) { g.Nodes[5].Attr[0].T.Dims = []int64{1} },
		"type":        func(g *Graph) { g.Weights[0].Kind = 7 },
		"width":       func(g *Graph) { g.Weights[1].Dims[0] = 1 },
		"order":       func(g *Graph) { slices.Reverse(g.Nodes[8].In) },
		"source":      func(g *Graph) { g.Nodes[1].In[0] = "s" },
		"branch":      func(g *Graph) { g.Nodes = append(g.Nodes, node("Neg", "extra", "d")) },
		"output":      func(g *Graph) { g.Outputs = append(g.Outputs, value("m", "B", "one")) },
		"interleaved": func(g *Graph) { g.Nodes = slices.Insert(g.Nodes, 5, node("Neg", "extra", "x")) },
		"attribute":   func(g *Graph) { g.Nodes[8].Attr = []*Attribute{{Name: "unknown"}} },
	} {
		t.Run(name, func(t *testing.T) {
			g := decomposedNorm()
			change(g)
			if got, fused := fuseLayerNorm(g, 14); len(fused) != 0 || !slices.Equal(got.Nodes, g.Nodes) {
				t.Fatal("unexpected fusion")
			}
		})
	}
}

func TestAOTFusionOption(t *testing.T) {
	for _, disabled := range []bool{true, false} {
		m := &Model{Graph: decomposedNorm(), Sets: []*Set{{Version: 14}}}
		raw, err := proto.Marshal(m)
		if err != nil {
			t.Fatal(err)
		}
		dir := filepath.Join(t.TempDir(), "net")
		if err := generateAOT(raw, dir, nil, aotOptions{disableFusion: disabled}); err != nil {
			t.Fatal(err)
		}
		data, err := os.ReadFile(filepath.Join(dir, "model.go"))
		if err != nil {
			t.Fatal(err)
		}
		if strings.Contains(string(data), "fusedLayerNorm(") == disabled || strings.Contains(string(data), "pow(") != disabled {
			t.Fatalf("disableFusion=%v", disabled)
		}
		m.Graph.Outputs = append(m.Graph.Outputs, value("d", "B", "D"))
		raw, err = proto.Marshal(m)
		if err != nil {
			t.Fatal(err)
		}
		plain := filepath.Join(t.TempDir(), "plain")
		if err := generateAOT(raw, plain, nil, aotOptions{disableFusion: disabled}); err != nil {
			t.Fatal(err)
		}
		if data, err := os.ReadFile(filepath.Join(plain, "model.go")); err != nil || !strings.Contains(string(data), "pow(") {
			t.Fatal("public intermediate must retain Pow", err)
		}
		m.Graph.Nodes[4].Attr = append(m.Graph.Nodes[4].Attr, m.Graph.Nodes[4].Attr[0])
		raw, err = proto.Marshal(m)
		if err != nil {
			t.Fatal(err)
		}
		if err := generateAOT(raw, filepath.Join(t.TempDir(), "bad"), nil, aotOptions{disableFusion: disabled}); err == nil || !strings.Contains(err.Error(), "duplicate attribute") {
			t.Fatalf("invalid graph: %v", err)
		}
	}
}

func TestLayerNormRun(t *testing.T) {
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "go.mod"), []byte("module example.org/compare\n\ngo 1.27.0\n"), 0600); err != nil {
		t.Fatal(err)
	}
	g := decomposedNorm()
	g.Inputs[0].Name = "input"
	g.Nodes = append([]*Node{node("Neg", "prev", "input"), node("Neg", "x", "prev")}, g.Nodes...)
	g.Nodes = append(g.Nodes, node("Neg", "tmp", "y"), node("Neg", "copy", "tmp"), node("Add", "sum", "copy", "y"))
	g.Outputs = append(g.Outputs, value("sum", "B", "W"))
	raw, err := proto.Marshal(&Model{Graph: g, Sets: []*Set{{Version: 11}}})
	if err != nil {
		t.Fatal(err)
	}
	for _, pkg := range []string{"on", "off"} {
		if err := generateAOT(raw, filepath.Join(root, pkg), nil, aotOptions{disableFusion: pkg == "off"}); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(root, "compare_test.go"), []byte(layerNormComparison), 0600); err != nil {
		t.Fatal(err)
	}
	cmd := exec.CommandContext(t.Context(), "go", "test", ".")
	cmd.Dir = root
	cmd.Env = append(os.Environ(), "GOWORK=off")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("%v: %s", err, out)
	}
}

const layerNormComparison = `package compare

import (
	"example.org/compare/off"
	"example.org/compare/on"
	"fmt"
	"math"
	"slices"
	"testing"
)

func TestCompare(t *testing.T) {
	a, err := on.Load("on/weights.bin")
	if err != nil {
		t.Fatal(err)
	}
	b, err := off.Load("off/weights.bin")
	if err != nil {
		t.Fatal(err)
	}
	for i, row := range [][]float32{{1}, {1, 2}, {1, 2, 3}, {1, 1, 1}, {1, 1.0000001, 1.0000002}, {1e20, -1e20, 0}, {math.MaxFloat32, -math.MaxFloat32}, {float32(math.NaN()), 0, 1}} {
		t.Run(fmt.Sprint(i), func(t *testing.T) {
			t.Parallel()
			for _, n := range []int{1, 513, 2} {
				data := slices.Repeat(row, n)
				shape := []int{n, len(row)}
				x, e := a.Run(t.Context(), on.Input{Input: on.Tensor{Shape: shape, Data: data}})
				y, f := b.Run(t.Context(), off.Input{Input: off.Tensor{Shape: shape, Data: data}})
				if fmt.Sprint(e) != fmt.Sprint(f) {
					t.Fatalf("errors %v vs %v", e, f)
				}
				if e != nil {
					continue
				}
				if !slices.Equal(x.Y.Shape, y.Y.Shape) || !slices.Equal(x.Y.Data, y.Y.Data) || !slices.Equal(x.Sum.Data, y.Sum.Data) {
					t.Fatal("output mismatch")
				}
				x.Y.Data[0]++
				if !slices.Equal(x.Sum.Data, y.Sum.Data) || !slices.Equal(data, slices.Repeat(row, n)) {
					t.Fatal("alias")
				}
			}
		})
	}
}
`
