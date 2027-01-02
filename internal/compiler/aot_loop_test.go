package compiler

import (
	"slices"
	"testing"
)

func TestLoopReferences(t *testing.T) {
	g := decomposedNorm()
	g.Nodes = append(g.Nodes, node("Reshape", "table", "y", "shape"), node("Neg", "other", "y"))
	loop := node("Loop", "scan", "count", "yes")
	g.Nodes = append(g.Nodes, loop, node("Neg", "late", "other"))
	g.Outputs = []*Value{value("scan", "B", "D")}
	i := len(g.Nodes) - 2
	if !slices.Contains(bufferReleases(g)[i-1], "y") {
		t.Fatal("missing control")
	}
	p := rowLoop{trip: "count", cond: "yes", starts: "s", ends: "e", ids: "ids", axis: "axis", table: "table"}
	n := p.analysis(loop)
	if !slices.Equal(loop.In, []string{"count", "yes"}) || !slices.Equal(n.In, []string{"count", "yes", "s", "e", "ids", "axis", "table", "yes"}) {
		t.Fatal("capture occurrences")
	}
	g.Nodes[i] = n
	f, set := fuseLayerNorm(g, 14)
	if len(set) != 1 || f.Nodes[len(f.Nodes)-2] != n || !slices.Contains(bufferReleases(f)[len(f.Nodes)-2], "y") {
		t.Fatal("fused capture")
	}
	g.Outputs = append(g.Outputs, value("table", "B", "D"))
	for _, names := range bufferReleases(g) {
		if slices.Contains(names, "y") {
			t.Fatal("released output")
		}
	}
	p.table = "m"
	g.Nodes[i] = p.analysis(loop)
	if _, set := fuseLayerNorm(g, 14); len(set) != 0 {
		t.Fatal("fused captured intermediate")
	}
}

func TestLoopSharedWeights(t *testing.T) {
	g := &Graph{Weights: []*Tensor{{Name: "w", Kind: 1, Dims: []int64{256, 48}}, {Name: "r", Kind: 1, Floats: []float32{1.41421356}}},
		Nodes: []*Node{node("MatMul", "m", "x", "w"), node("Div", "d", "x", "r"), node("Erf", "z", "d")}}
	if !packedWeights(g)["w"] || !erfInputs(g)["d"] {
		t.Fatal("missing controls")
	}
	for _, key := range []string{"w", "d"} {
		p := rowLoop{table: key}
		g.Nodes = append(g.Nodes, p.analysis(node("Loop", "scan", "count", "yes")))
		if packedWeights(g)["w"] == (key == "w") || erfInputs(g)["d"] == (key == "d") {
			t.Fatal(key)
		}
		g.Nodes = g.Nodes[:3]
	}
}

func TestLoopAxisUses(t *testing.T) {
	axis := node("Constant", "axis")
	axis.Attr = []*Attribute{{Name: "value", Kind: 4, T: &Tensor{Kind: 6, Int32s: []int32{0}}}}
	part := node("Slice", "part", "x", "zero", "last", "zero", "step")
	sum := node("CumSum", "sum", "part", "axis")
	join := node("Concat", "joined", "zero", "sum")
	join.Attr = []*Attribute{{Name: "axis", Kind: 2}}
	g := &Graph{Weights: []*Tensor{{Name: "zero", Kind: 7, Dims: []int64{1}, Ints: []int64{0}}, {Name: "last", Kind: 7, Dims: []int64{1}, Ints: []int64{-1}}, {Name: "step", Kind: 7, Dims: []int64{1}, Ints: []int64{1}}}, Nodes: []*Node{axis, part, sum, join}}
	if len(prefixCalls(cumSumAxes(g))) != 3 {
		t.Fatal("missing prefix")
	}
	for _, name := range []string{"axis", "part", "sum"} {
		p := rowLoop{ids: name}
		g.Nodes = append(g.Nodes, p.analysis(node("Loop", "scan", "trip", "yes")))
		c := cumSumAxes(g)
		if (c.Nodes[0] == axis) != (name == "axis") || len(prefixCalls(c)) != 0 {
			t.Fatal(name)
		}
		g.Nodes = g.Nodes[:4]
	}
}

func TestLoopAnalysisDoesNotRewriteInputs(t *testing.T) {
	x := node("Loop", "scan", "trip", "yes")
	p := rowLoop{trip: "trip", cond: "yes", starts: "lo", ends: "hi", ids: "ids", axis: "axis", table: "table"}
	x.In = append(make([]string, 0, 8), x.In...)
	y := p.analysis(x)
	y.In[0] = "changed"
	if x.In[0] != "trip" || x.In[:8][2] != "" {
		t.Fatal("modified input storage")
	}
}
