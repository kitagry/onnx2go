package compiler

import (
	"fmt"
	"math"
	"slices"
)

func fuseLayerNorm(g *Graph, version int64) (*Graph, map[*Node]bool) {
	if version != 11 && version != 14 {
		return g, nil
	}
	uses := map[string]int{}
	constants := map[string]*Tensor{}
	for _, t := range g.Weights {
		constants[t.Name] = t
	}
	for _, v := range g.Outputs {
		uses[v.Name]++
	}
	for _, n := range g.Nodes {
		for _, k := range n.In {
			uses[k]++
		}
		if n.Op == "Constant" {
			constants[n.Out[0]] = n.Attr[0].T
		}
	}
	out := *g
	out.Nodes = nil
	fused := map[*Node]bool{}
	for i := 0; i < len(g.Nodes); {
		if g.Nodes[i].Op == "ReduceMean" {
			if f, count := matchLayerNorm(g.Nodes[i:], uses, constants); f != nil {
				for _, n := range g.Nodes[i : i+count] {
					if n.Op == "Constant" {
						out.Nodes = append(out.Nodes, n)
					}
				}
				out.Nodes = append(out.Nodes, f)
				fused[f] = true
				i += count
				continue
			}
		}
		out.Nodes = append(out.Nodes, g.Nodes[i])
		i++
	}
	return &out, fused
}

func lastMean(n *Node) bool {
	last := false
	for _, a := range n.Attr {
		switch a.Name {
		case "axes":
			last = slices.Equal(a.Ints, []int64{-1})
		case "keepdims":
			if a.I != 1 {
				return false
			}
		default:
			return false
		}
	}
	return last
}

func matchLayerNorm(nodes []*Node, uses map[string]int, constants map[string]*Tensor) (*Node, int) {
	ops := [...]string{"ReduceMean", "Sub", "Pow", "ReduceMean", "Add", "Sqrt", "Div", "Mul", "Add"}
	var seq [len(ops)]*Node
	i := 0
	for j, op := range ops {
		for i < len(nodes) && nodes[i].Op == "Constant" {
			i++
		}
		if i == len(nodes) || nodes[i].Op != op {
			return nil, 0
		}
		n := nodes[i]
		if op == "ReduceMean" {
			if !lastMean(n) {
				return nil, 0
			}
		} else if len(n.Attr) != 0 {
			return nil, 0
		}
		want := 1
		if op == "Sub" {
			want = 2
		}
		if j < len(ops)-1 && uses[n.Out[0]] != want {
			return nil, 0
		}
		seq[j] = n
		i++
	}
	x := seq[0].In[0]
	output := func(j int) string { return seq[j].Out[0] }
	if seq[1].In[0] != x || seq[1].In[1] != output(0) || seq[6].In[0] != output(1) || seq[6].In[1] != output(5) {
		return nil, 0
	}
	for _, j := range []int{2, 3, 4, 5, 7, 8} {
		if seq[j].In[0] != output(j-1) {
			return nil, 0
		}
	}
	scalar := func(k string) float32 {
		t := constants[k]
		if t == nil || t.Kind != 1 || len(t.Dims) != 0 {
			return 0
		}
		return t.float(0)
	}
	epsilon := seq[4].In[1]
	eps := scalar(epsilon)
	if scalar(seq[2].In[1]) != 2 || !(eps > 0 && eps <= math.MaxFloat32) {
		return nil, 0
	}
	scale, bias := seq[7].In[1], seq[8].In[1]
	s, b := constants[scale], constants[bias]
	if s == nil || b == nil || s.Kind != 1 || b.Kind != 1 || len(s.Dims) != 1 || !slices.Equal(s.Dims, b.Dims) {
		return nil, 0
	}
	// Use Add's storage lifetime for the fused output.
	return &Node{Op: "Add", In: []string{x, scale, bias, epsilon}, Out: seq[8].Out}, i
}

func (a *aotGenerator) emitLayerNorm(i int, n *Node) {
	a.sources["fusedLayerNorm"] = true
	name := fmt.Sprintf("v%d", i)
	pool := "nil"
	if a.sources["release"] {
		pool = "&ws"
	}
	fmt.Fprintf(&a.code, "if err:=ctx.Err();err!=nil{return Output{},err}\n%s:=fusedLayerNorm(%s,%s,%s,%s,%s)\nif err:=finite(%s);err!=nil{return Output{},err}\n", name, a.lookup(n.In[0]).expr, a.lookup(n.In[1]).expr, a.lookup(n.In[2]).expr, a.lookup(n.In[3]).expr, pool, name)
	a.define(n.Out[0], aotValue{expr: name, kind: 1})
}
