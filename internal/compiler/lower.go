package compiler

import (
	"fmt"
	"github.com/kitagry/onnx2go/internal/compiler/matrix"
)

func Lower(p *Plan, optimize bool) (matrix.Program, error) {
	prog := matrix.Program{Optional: p.Optional, Inputs: map[string][]string{}, Constants: map[string]matrix.Tensor{}, Outputs: p.Outputs}
	if p.Encoder != nil || p.StaticEmbedding != nil {
		return prog, fmt.Errorf("expected matrix graph")
	}
	for _, k := range p.Inputs {
		prog.Inputs[k] = p.Shapes[k]
	}
	convert := func(t *Tensor) matrix.Tensor {
		cols := int(t.Dims[len(t.Dims)-1])
		rows := 1
		if len(t.Dims) == 2 {
			rows = int(t.Dims[0])
		}
		data := make([]float32, rows*cols)
		for i := range data {
			data[i] = t.float(i)
		}
		return matrix.Tensor{Rows: rows, Cols: cols, Data: data}
	}
	for k, t := range p.Constants {
		prog.Constants[k] = convert(t)
	}
	uses := map[string]int{}
	for _, k := range p.Outputs {
		uses[k]++
	}
	for _, n := range p.Nodes {
		for _, k := range n.In {
			uses[k]++
		}
	}
	producer := map[string]int{}
	for _, n := range p.Nodes {
		s := matrix.Step{Op: n.Op, A: n.In[0], Out: n.Out[0]}
		if len(n.In) == 2 {
			s.B = n.In[1]
		}
		a, ac := prog.Constants[s.A]
		b, bc := prog.Constants[s.B]
		if optimize && ac && (s.B == "" || bc) {
			y, e := s.Apply(a, b, nil)
			if e != nil {
				return prog, e
			}
			prog.Constants[s.Out] = y
			continue
		}
		if i, ok := producer[s.A]; optimize && ok && s.Op == "Relu" && uses[s.A] == 1 {
			prog.Steps[i].Relu = true
			prog.Steps[i].Out = s.Out
			producer[s.Out] = i
			continue
		}
		producer[s.Out] = len(prog.Steps)
		prog.Steps = append(prog.Steps, s)
	}
	last := map[string]int{}
	for i, s := range prog.Steps {
		last[s.A] = i
		last[s.B] = i
	}
	for _, k := range p.Outputs {
		last[k] = len(prog.Steps)
	}
	for k := range prog.Constants {
		if _, used := last[k]; !used {
			delete(prog.Constants, k)
		}
	}
	var until []int
	for i, s := range prog.Steps {
		slot := len(until)
		if optimize {
			for j, end := range until {
				if end < i {
					slot = j
					break
				}
			}
		}
		if slot == len(until) {
			until = append(until, 0)
		}
		until[slot] = last[s.Out]
		prog.Steps[i].Slot = slot
	}
	for k, t := range p.Defaults {
		prog.Constants[k] = convert(t)
	}
	prog.Slots = len(until)
	return prog, nil
}
