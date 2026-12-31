package compiler

import (
	"os"
	"slices"
	"testing"
)

func TestMiniLM(t *testing.T) {
	path := os.Getenv("MINILM_MODEL")
	if path == "" {
		t.Skip("set MINILM_MODEL")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	m, err := Decode(data)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Analyze(m); err != nil {
		t.Fatal(err)
	}
	for op, mutate := range map[string]func(*Node){
		"Softmax":         func(n *Node) { n.Attr[0].I = 1 },
		"ConstantOfShape": func(n *Node) { n.Attr[0].T.Raw[0] = 2 },
		"Reshape":         func(n *Node) { n.Attr[0].I = 1 },
		"Slice":           func(n *Node) { n.In[1] = n.In[3] },
		"Expand":          func(n *Node) { n.In[1] = n.In[0] },
	} {
		t.Run(op, func(t *testing.T) {
			for i, n := range m.Graph.Nodes {
				if n.Op != op {
					continue
				}
				changed := *n
				changed.In = slices.Clone(n.In)
				changed.Attr = slices.Clone(n.Attr)
				if len(changed.Attr) > 0 {
					attr := *changed.Attr[0]
					changed.Attr[0] = &attr
					if attr.T != nil {
						tensor := *attr.T
						tensor.Raw = slices.Clone(tensor.Raw)
						attr.T = &tensor
					}
				}
				mutate(&changed)
				m.Graph.Nodes[i] = &changed
				defer func() { m.Graph.Nodes[i] = n }()
				if _, err := Analyze(m); err == nil {
					t.Fatal("accepted invalid graph")
				}
				return
			}
			t.Fatal("operator missing")
		})
	}
}
