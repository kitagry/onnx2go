package matrix

import (
	"context"
	"fmt"
	"math"
	"slices"
	"strconv"
)

type Tensor struct {
	Rows, Cols int
	Data       []float32
}
type Step struct {
	Op, A, B, Out string
	Relu          bool
	Slot          int
}
type Program struct {
	Inputs    map[string][]string
	Optional  map[string]bool
	Constants map[string]Tensor
	Outputs   []string
	Steps     []Step
	Slots     int
}

func (s Step) Apply(a, b Tensor, buf []float32) (Tensor, error) {
	r, c := a.Rows, a.Cols
	if s.Op == "MatMul" {
		c = b.Cols
	} else if s.B != "" {
		r = max(r, b.Rows)
	}
	if r > math.MaxInt/4/c {
		return Tensor{}, fmt.Errorf("shape overflow at %q", s.Out)
	}
	n := r * c
	if cap(buf) < n {
		buf = make([]float32, n)
	}
	y := buf[:n]
	if s.Op == "Softmax" {
		for start := 0; start < n; start += c {
			row := a.Data[start : start+c]
			peak := float64(slices.Max(row))
			var sum float64
			for _, x := range row {
				sum += math.Exp(float64(x) - peak)
			}
			for j, x := range row {
				y[start+j] = float32(math.Exp(float64(x)-peak) / sum)
			}
		}
		return Tensor{r, c, y}, nil
	}
	for i := range y {
		var v float32
		switch s.Op {
		case "MatMul":
			for k, x := range a.Data[i/c*a.Cols:][:a.Cols] {
				v += x * b.Data[k*c+i%c]
			}
		case "Add":
			v = a.Data[i%len(a.Data)] + b.Data[i%len(b.Data)]
		case "Mul":
			v = a.Data[i%len(a.Data)] * b.Data[i%len(b.Data)]
		case "Relu", "OptionalGetElement":
			v = a.Data[i]
		}
		if !finite(v) {
			return Tensor{}, fmt.Errorf("nonfinite output at %q", s.Out)
		}
		if s.Relu || s.Op == "Relu" {
			v = max(v, 0)
		}
		y[i] = v
	}
	return Tensor{r, c, y}, nil
}
func finite(x float32) bool { return math.Float32bits(x)&0x7f800000 != 0x7f800000 }
func (p Program) RunMap(inputs map[string]Tensor) (map[string]Tensor, error) {
	return p.run(context.Background(), inputs)
}
func (p Program) run(ctx context.Context, inputs map[string]Tensor) (map[string]Tensor, error) {
	for k := range inputs {
		if _, ok := p.Inputs[k]; !ok {
			return nil, fmt.Errorf("unknown input %q", k)
		}
	}
	values := map[string]Tensor{}
	for k, v := range p.Constants {
		values[k] = v
	}
	symbols := map[string]int{}
	for k, dims := range p.Inputs {
		t, ok := inputs[k]
		if !ok && p.Optional[k] {
			continue
		}
		if !ok {
			t = p.Constants[k]
		}
		if t.Rows <= 0 || t.Cols <= 0 || len(t.Data)%t.Cols != 0 || len(t.Data)/t.Cols != t.Rows {
			return nil, fmt.Errorf("invalid input %q", k)
		}
		for i, size := range []int{t.Rows, t.Cols} {
			d := dims[i]
			expected, err := strconv.Atoi(d)
			if err != nil {
				expected = symbols[d]
				symbols[d] = size
			}
			if expected != 0 && size != expected {
				return nil, fmt.Errorf("dimension %q of %q: got %d, expected %d", d, k, size, expected)
			}
		}
		for _, x := range t.Data {
			if !finite(x) {
				return nil, fmt.Errorf("nonfinite input %q", k)
			}
		}
		values[k] = t
	}
	slots := make([][]float32, p.Slots)
	for _, s := range p.Steps {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		a, ok := values[s.A]
		if !ok {
			return nil, fmt.Errorf("missing optional value %q", s.A)
		}
		y, e := s.Apply(a, values[s.B], slots[s.Slot])
		if e != nil {
			return nil, e
		}
		values[s.Out] = y
		slots[s.Slot] = y.Data
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	out := map[string]Tensor{}
	for _, k := range p.Outputs {
		t := values[k]
		if _, ok := p.Constants[k]; ok {
			t.Data = slices.Clone(t.Data)
		}
		out[k] = t
	}
	return out, nil
}
