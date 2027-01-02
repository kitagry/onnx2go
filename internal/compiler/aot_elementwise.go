package compiler

import (
	"fmt"
	"slices"
	"strings"
)

type elementPlan struct {
	start, end       int
	tensors, scalars []string
}

func (a *aotGenerator) planElements(g *Graph, fused map[*Node]bool) map[int]elementPlan {
	uses := map[string]int{}
	constants := map[string]*Tensor{}
	owned := map[string]bool{}
	borrowed := map[string]bool{}
	for _, x := range g.Inputs {
		borrowed[x.Name] = true
	}
	for _, x := range g.Weights {
		constants[x.Name] = x
	}
	for _, x := range g.Outputs {
		uses[x.Name]++
	}
	for _, n := range g.Nodes {
		for _, x := range n.In {
			uses[x]++
		}
		if n.Op == "Constant" {
			constants[n.Out[0]] = n.Attr[0].T
		}
		for _, x := range n.Out {
			owned[x] = usesWorkspace(n.Op) || n.Op == "Sub"
		}
	}
	plans := map[int]elementPlan{}
	for i := 0; i < len(g.Nodes); i++ {
		p := elementPlan{start: i, end: i}
		prev := ""
		input := ""
	chain:
		for j := i; j < len(g.Nodes); j++ {
			n := g.Nodes[j]
			if n.Op == "Constant" && j > i {
				continue
			}
			switch n.Op {
			case "Add", "Sub", "Mul", "Neg", "Div", "Erf":
			default:
				break chain
			}
			if fused[n] || n.Domain != "" || a.lookup(n.Out[0]).kind != 1 || prev != "" && (!slices.Contains(n.In, prev) || uses[prev] != 1) {
				break
			}
			if n.Op == "Div" {
				d := constants[n.In[1]]
				if d == nil || len(d.Dims) != 0 || d.float(0) == 0 {
					break
				}
			}
			next := p
			for _, x := range n.In {
				if x == prev {
					continue
				}
				if t := constants[x]; t != nil {
					if len(t.Dims) != 0 {
						break chain
					}
					if !slices.Contains(next.scalars, x) {
						next.scalars = append(next.scalars, x)
					}
				} else {
					if borrowed[x] {
						if input != "" && input != x {
							break chain
						}
						input = x
					} else if !owned[x] {
						break chain
					}
					if !slices.Contains(next.tensors, x) {
						next.tensors = append(next.tensors, x)
					}
				}
			}
			if len(next.tensors) == 0 {
				break
			}
			p = next
			p.end = j
			prev = n.Out[0]
		}
		if p.end > i {
			plans[i] = p
			i = p.end
		}
	}
	return plans
}

func (a *aotGenerator) ensureWorkspace() {
	if !a.sources["release"] {
		a.code.WriteString("var ws workspace\n")
		a.sources["release"] = true
	}
}

func (a *aotGenerator) release(names []string) {
	for _, name := range names {
		v := a.lookup(name)
		if v.kind == 1 {
			a.ensureWorkspace()
			fmt.Fprintf(&a.code, "ws.release(%s)\n", v.expr)
		}
	}
}

func (a *aotGenerator) emitElements(p elementPlan, nodes []*Node, releases [][]string, shapes map[string]bool) {
	for i := p.start; i <= p.end; i++ {
		if nodes[i].Op == "Constant" {
			a.node(i, nodes[i], shapes, "")
		}
	}
	kernel := a.elementKernel(p, nodes)
	idx := slices.Index(a.kernels, kernel)
	if idx < 0 {
		idx = len(a.kernels)
		a.kernels = append(a.kernels, kernel)
	}
	args := []string{"&ws"}
	for _, x := range p.tensors {
		args = append(args, a.lookup(x).expr)
	}
	for _, x := range p.scalars {
		args = append(args, a.lookup(x).expr+".Data[0]")
	}
	a.ensureWorkspace()
	c := &a.code
	out := fmt.Sprintf("joined%d", p.end)
	fmt.Fprintf(c, "var %s Tensor\nif ctx.Done()==nil {if y,ok:=elementwise%d(%s);ok{\n%s=y\n", out, idx, strings.Join(args, ","), out)
	for _, r := range releases[p.start : p.end+1] {
		for _, x := range r {
			if slices.Contains(p.tensors, x) {
				a.release([]string{x})
			}
		}
	}
	fmt.Fprintf(c, "}}\nif %s.Data==nil {\n", out)
	for i := p.start; i <= p.end; i++ {
		if nodes[i].Op != "Constant" {
			a.node(i, nodes[i], shapes, "")
		}
		a.release(releases[i])
	}
	key := nodes[p.end].Out[0]
	v := a.lookup(key)
	fmt.Fprintf(c, "%s=%s\n}\n", out, v.expr)
	v.expr = out
	a.values[key] = v
}
