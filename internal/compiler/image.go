package compiler

import (
	"math"
	"slices"
	"strconv"
)

func (p *Plan) flattenImage(version int64) {
	key := p.Inputs[0]
	dims := p.Shapes[key]
	check(len(p.Nodes) > 0 && !p.Optional[key] && p.Defaults[key] == nil, "expected required image input")
	index := -1
	for i, next := range p.Nodes {
		if slices.Contains(next.In, key) {
			check(index < 0, "expected a single image consumer")
			index = i
		}
	}
	check(index >= 0, "unused image input")
	n := p.Nodes[index]
	p.Nodes = slices.Delete(p.Nodes, index, index+1)
	check(n.Domain == "" && len(n.Out) == 1 && len(n.In) > 0 && n.In[0] == key && len(n.Attr) <= 1, "expected leading Flatten or Reshape")
	cols := 1
	for _, d := range dims[1:] {
		size, err := strconv.Atoi(d)
		check(err == nil && size > 0 && size <= math.MaxInt/4/cols, "invalid image dimension %q", d)
		cols *= size
	}
	switch n.Op {
	case "Flatten":
		check(len(n.In) == 1, "expected one Flatten input")
		for _, a := range n.Attr {
			check(a.Name == "axis" && a.Kind == 2 && a.I == 1, "expected Flatten axis 1")
		}
	case "Reshape":
		check(len(n.In) == 2, "expected Reshape with constant shape")
		for _, a := range n.Attr {
			check(version >= 14 && a.Name == "allowzero" && a.Kind == 2 && (a.I == 0 || a.I == 1), "invalid Reshape attribute")
		}
		name := n.In[1]
		t := p.Constants[name]
		check(t != nil && t.Kind == 7 && slices.Equal(t.Dims, []int64{2}) && t.integer(0) > 0 && strconv.FormatInt(t.integer(0), 10) == dims[0] && t.integer(1) == int64(cols), "expected batch-preserving Reshape")
		for _, next := range p.Nodes {
			check(!slices.Contains(next.In, name), "shared Reshape shape")
		}
		delete(p.Constants, name)
	default:
		check(false, "expected leading Flatten or Reshape")
	}
	p.ImageInput = key
	p.Inputs[0] = n.Out[0]
	p.Shapes[n.Out[0]] = []string{dims[0], strconv.Itoa(cols)}
}

func (p *Plan) batchNorm(n *Node, version int64, fresh func(string) string) {
	check(len(n.In) == 5 && len(n.Out) == 1, "expected inference BatchNormalization")
	eps := float32(1e-5)
	seen := map[string]bool{}
	for _, a := range n.Attr {
		check(!seen[a.Name], "duplicate BatchNormalization attribute")
		seen[a.Name] = true
		switch a.Name {
		case "epsilon":
			check(a.Kind == 1 && a.F > 0 && !math.IsInf(float64(a.F), 0), "invalid epsilon")
			eps = a.F
		case "momentum":
			check(a.Kind == 1 && a.F >= 0 && a.F <= 1, "invalid momentum")
		case "training_mode":
			check(version >= 14 && a.Kind == 2 && a.I == 0, "expected inference mode")
		default:
			check(false, "unknown BatchNormalization attribute %q", a.Name)
		}
	}
	var params [4]*Tensor
	for i, k := range n.In[1:] {
		t := p.Constants[k]
		check(t != nil && len(t.Dims) == 1 && (i == 0 || t.Dims[0] == params[0].Dims[0]), "expected constant channel vector %q", k)
		params[i] = t
	}
	scale, mean, variance := params[0], params[2], params[3]
	mul := make([]float32, scale.Dims[0])
	offset := make([]float32, len(mul))
	for i := range mul {
		check(variance.float(i) >= 0, "negative variance")
		mul[i] = scale.float(i) / float32(math.Sqrt(float64(variance.float(i))+float64(eps)))
		offset[i] = -mean.float(i)
	}
	vector := func(data []float32) string {
		k := fresh(n.Out[0])
		t := &Tensor{Kind: 1, Dims: scale.Dims, Floats: data}
		p.Shapes[k] = validateTensor(t)
		p.Constants[k] = t
		return k
	}
	centered, scaled := fresh(n.Out[0]), fresh(n.Out[0])
	p.Nodes = append(p.Nodes,
		&Node{Op: "Add", In: []string{n.In[0], vector(offset)}, Out: []string{centered}},
		&Node{Op: "Mul", In: []string{centered, vector(mul)}, Out: []string{scaled}},
		&Node{Op: "Add", In: []string{scaled, n.In[2]}, Out: n.Out},
	)
}
