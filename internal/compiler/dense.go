package compiler

import "fmt"

func (p *Plan) expandDense(source map[string]*Node, version int64) {
	fresh := func(base string) string {
		for i := 0; ; i++ {
			key := fmt.Sprintf("%s.%d", base, i)
			if _, ok := source[key]; !ok {
				source[key] = nil
				return key
			}
		}
	}
	transposed := map[string]string{}
	nodes := p.Nodes
	p.Nodes = nil
	for _, n := range nodes {
		if n.Domain == "" && n.Op == "BatchNormalization" {
			p.batchNorm(n, version, fresh)
			continue
		}
		if n.Domain != "" || (n.Op != "Gemm" && n.Op != "Softmax") {
			p.Nodes = append(p.Nodes, n)
			continue
		}
		check(len(n.Out) == 1, "invalid %s outputs", n.Op)
		if n.Op == "Softmax" {
			check(len(n.Attr) <= 1, "invalid Softmax attributes")
			for _, a := range n.Attr {
				check(a.Name == "axis" && a.Kind == 2 && (a.I == 1 || a.I == -1), "expected row Softmax")
			}
			p.Nodes = append(p.Nodes, &Node{Op: n.Op, In: n.In, Out: n.Out})
			continue
		}
		check(len(n.In) == 2 || len(n.In) == 3, "invalid Gemm inputs")
		transpose := false
		seen := map[string]bool{}
		for _, a := range n.Attr {
			check(!seen[a.Name], "duplicate Gemm attribute %q", a.Name)
			seen[a.Name] = true
			switch a.Name {
			case "alpha", "beta":
				check(a.Kind == 1 && a.F == 1, "expected Gemm %s=1", a.Name)
			case "transA":
				check(a.Kind == 2 && a.I == 0, "expected Gemm transA=0")
			case "transB":
				check(a.Kind == 2 && (a.I == 0 || a.I == 1), "invalid Gemm transB")
				transpose = a.I == 1
			default:
				check(false, "unknown Gemm attribute %q", a.Name)
			}
		}
		a, b := n.In[0], n.In[1]
		if transpose && transposed[b] == "" {
			w := p.Constants[b]
			check(w != nil && len(w.Dims) == 2, "expected constant matrix for Gemm transB")
			rows, cols := int(w.Dims[0]), int(w.Dims[1])
			t := &Tensor{Kind: 1, Dims: []int64{int64(cols), int64(rows)}, Floats: make([]float32, rows*cols)}
			for i := range t.Floats {
				t.Floats[i] = w.float(i%rows*cols + i/rows)
			}
			key := fresh(b)
			transposed[b] = key
			p.Constants[key] = t
			p.Shapes[key] = validateTensor(t)
		}
		if transpose {
			b = transposed[b]
		}
		product := &Node{Op: "MatMul", In: []string{a, b}, Out: n.Out}
		p.Nodes = append(p.Nodes, product)
		if len(n.In) == 3 && n.In[2] != "" {
			bias := p.Shapes[n.In[2]]
			check(len(bias) == 1 || len(bias) == 2 && bias[0] == "1", "expected Gemm row bias")
			product.Out = []string{fresh(n.Out[0])}
			p.Nodes = append(p.Nodes, &Node{Op: "Add", In: []string{product.Out[0], n.In[2]}, Out: n.Out})
		}
	}
}
