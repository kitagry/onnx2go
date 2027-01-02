package compiler

func aotOpset(m *Model) int64 {
	check(len(m.Sets) == 1 && m.Sets[0].Domain == "", "expected a single default opset")
	version := m.Sets[0].Version
	check(version == 11 || version == 14 || version == 17 || version == 18, "unsupported default opset %d", version)
	for i, n := range m.Graph.Nodes {
		switch n.Op {
		case "LayerNormalization":
			check(version >= 17, "LayerNormalization requires opset 17 at node %d", i)
		case "LessOrEqual":
			check(version >= 12, "LessOrEqual requires opset 12 at node %d", i)
		case "Split":
			check(version >= 13, "unsupported Split in opset %d at node %d", version, i)
		case "Squeeze", "Unsqueeze":
			check(version >= 13 || len(n.In) == 1, "expected one %s input at node %d", n.Op, i)
		}
	}
	return version
}
