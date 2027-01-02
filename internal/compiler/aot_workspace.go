package compiler

func usesWorkspace(op string) bool {
	switch op {
	case "Pow", "ReduceMean", "Add", "Mul", "Div", "MatMul", "Gemm", "BatchNormalization", "Neg", "Erf", "LayerNormalization", "Transpose", "Softmax", "Split", "Concat", "Slice":
		return true
	}
	return false
}

func bufferReleases(g *Graph) [][]string {
	storage := map[string]string{}
	last := map[string]int{}
	for i, n := range g.Nodes {
		for _, k := range n.In {
			if name := storage[k]; name != "" {
				last[name] = i
			}
		}
		if len(n.Out) == 0 {
			continue
		}
		if usesWorkspace(n.Op) {
			for _, out := range n.Out {
				storage[out] = out
			}
		} else if len(n.In) > 0 && (n.Op == "Flatten" || n.Op == "Reshape" || n.Op == "Squeeze" || n.Op == "Unsqueeze") {
			storage[n.Out[0]] = storage[n.In[0]]
		}
	}
	for _, o := range g.Outputs {
		delete(last, storage[o.Name])
	}
	releases := make([][]string, len(g.Nodes))
	for _, n := range g.Nodes {
		for _, k := range n.Out {
			if i, ok := last[k]; ok && i+1 < len(g.Nodes) {
				releases[i] = append(releases[i], k)
			}
		}
	}
	return releases
}
