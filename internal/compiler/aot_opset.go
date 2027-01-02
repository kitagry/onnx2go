package compiler

func aotOpset(m *Model) int64 {
	var version int64
	var microsoft bool
	for _, set := range m.Sets {
		switch set.Domain {
		case "":
			check(version == 0 && set.Version > 0, "invalid default opset")
			version = set.Version
		case "com.microsoft":
			check(!microsoft && set.Version == 1, "invalid com.microsoft opset")
			microsoft = true
		default:
			panic(invalid("unsupported opset domain"))
		}
	}
	check(version == 11 || version == 14 || version == 17 || version == 18, "unsupported default opset %d", version)
	used := false
	for i, n := range m.Graph.Nodes {
		if n.Op == "FastGelu" {
			check(version == 14 && microsoft && n.Domain == "com.microsoft", "unsupported FastGelu at node %d", i)
			used = true
			continue
		}
		check(n.Domain == "", "unsupported domain at node %d", i)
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
	check(!microsoft || used, "unused com.microsoft opset")
	return version
}
