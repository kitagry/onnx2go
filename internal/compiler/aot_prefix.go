package compiler

import "slices"

func prefixCalls(g *Graph) map[*Node]string {
	uses := map[string]int{}
	producers := map[string]*Node{}
	constants := map[string]*Tensor{}
	for _, t := range g.Weights {
		constants[t.Name] = t
	}
	for _, v := range g.Outputs {
		uses[v.Name]++
	}
	for _, n := range g.Nodes {
		for _, name := range n.In {
			uses[name]++
		}
		if len(n.Out) != 1 || n.Out[0] == "" {
			continue
		}
		producers[n.Out[0]] = n
		if n.Op == "Constant" && len(n.In) == 0 && len(n.Attr) == 1 && n.Attr[0].Name == "value" && n.Attr[0].Kind == 4 {
			constants[n.Out[0]] = n.Attr[0].T
		}
	}
	is := func(name string, value int64, dims ...int64) bool {
		t := constants[name]
		return t != nil && t.Kind == 7 && slices.Equal(t.Dims, dims) && t.integer(0) == value
	}
	calls := map[*Node]string{}
	for _, join := range g.Nodes {
		if join.Op != "Concat" || len(join.In) != 2 || len(join.Attr) != 1 || !is(join.In[0], 0, 1) {
			continue
		}
		attr := join.Attr[0]
		if attr.Name != "axis" || attr.Kind != 2 || attr.I != 0 {
			continue
		}
		sum := producers[join.In[1]]
		if sum == nil || sum.Op != "CumSum" || len(sum.In) != 2 || uses[join.In[1]] != 1 || !is(sum.In[1], 0) {
			continue
		}
		part := producers[sum.In[0]]
		if part == nil || part.Op != "Slice" || len(part.In) != 5 || uses[sum.In[0]] != 1 {
			continue
		}
		if is(part.In[1], 0, 1) && is(part.In[2], -1, 1) && is(part.In[3], 0, 1) && is(part.In[4], 1, 1) {
			calls[part] = "prefixSlice"
			calls[sum] = "prefixCumSum"
			calls[join] = "prefixConcat"
		}
	}
	return calls
}
