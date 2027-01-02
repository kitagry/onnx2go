package compiler

import (
	"encoding/binary"
	"slices"
)

func cumSumAxes(g *Graph) *Graph {
	axes := map[string]bool{}
	for _, n := range g.Nodes {
		if n.Domain == "" && n.Op == "CumSum" && len(n.In) == 2 && n.In[1] != "" {
			axes[n.In[1]] = true
		}
	}
	if len(axes) == 0 {
		return g
	}
	for _, output := range g.Outputs {
		delete(axes, output.Name)
	}
	for _, n := range g.Nodes {
		for j, name := range n.In {
			if n.Domain != "" || n.Op != "CumSum" || len(n.In) != 2 || j != 1 {
				delete(axes, name)
			}
		}
	}
	graph := *g
	graph.Nodes = slices.Clone(g.Nodes)
	for i, n := range g.Nodes {
		if n.Domain != "" || n.Op != "Constant" || len(n.In) != 0 || len(n.Out) != 1 || !axes[n.Out[0]] || len(n.Attr) != 1 {
			continue
		}
		attr := *n.Attr[0]
		t := attr.T
		if attr.Name != "value" || attr.Kind != 4 || t == nil || t.Kind != 6 {
			continue
		}
		check(len(t.Dims) == 0 && t.Location == 0 && len(t.External) == 0 && len(t.Floats) == 0 && len(t.Ints) == 0, "invalid CumSum axis constant")
		var axis int32
		switch {
		case len(t.Raw) == 4 && len(t.Int32s) == 0:
			axis = int32(binary.LittleEndian.Uint32(t.Raw))
		case len(t.Raw) == 0 && len(t.Int32s) == 1:
			axis = t.Int32s[0]
		default:
			panic(invalid("invalid CumSum axis data"))
		}
		attr.T = &Tensor{Name: t.Name, Kind: 7, Ints: []int64{int64(axis)}}
		node := *n
		node.Attr = []*Attribute{&attr}
		graph.Nodes[i] = &node
	}
	return &graph
}
