package compiler

func aotOpset(m *Model) int64 {
	var version int64
	var microsoft bool
	unused := map[string]int64{
		"ai.onnx.ml":                 5,
		"ai.onnx.training":           1,
		"ai.onnx.preview.training":   1,
		"com.microsoft.experimental": 1,
		"com.microsoft.nchwc":        1,
		"org.pytorch.aten":           1,
	}
	for _, set := range m.Sets {
		switch set.Domain {
		case "":
			check(version == 0 && set.Version > 0, "invalid default opset")
			version = set.Version
		case "com.microsoft":
			check(!microsoft && set.Version == 1, "invalid com.microsoft opset")
			microsoft = true
		default:
			version, ok := unused[set.Domain]
			check(ok && set.Version == version, "unsupported or duplicate opset domain %q", set.Domain)
			delete(unused, set.Domain)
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
	check(len(m.Sets) == 1 || used, "unexpected additional opset imports")
	return version
}
