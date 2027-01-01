package model

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"slices"
)

type scalar interface{ float32 | int64 | bool }
type Tensor = tensor[float32]
type IntTensor = tensor[int64]
type BoolTensor = tensor[bool]
type tensor[T scalar] struct {
	Shape []int
	Data  []T
}
type Program struct {
	weights []Tensor
	ints    []IntTensor
}

func Load(path string) (Program, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return Program{}, err
	}
	if fmt.Sprintf("%x", sha256.Sum256(raw)) != checksum {
		return Program{}, fmt.Errorf("weight checksum")
	}
	data := make([]float32, floatCount)
	for i := range data {
		data[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
	}
	return weights(data, raw), nil
}
func validate[T scalar](t tensor[T], dims []int, symbols map[int]int) error {
	if len(t.Shape) != len(dims) {
		return fmt.Errorf("invalid rank")
	}
	size := 1
	for i, d := range dims {
		n := t.Shape[i]
		if d < 0 {
			if symbols[d] == 0 {
				symbols[d] = n
			}
			d = symbols[d]
		}
		if n <= 0 || n != d || n > math.MaxInt/4/size {
			return fmt.Errorf("invalid shape %v", t.Shape)
		}
		size *= n
	}
	if size != len(t.Data) {
		return fmt.Errorf("invalid data length")
	}
	return finite(t)
}
func output[T scalar](t tensor[T]) tensor[T] {
	return tensor[T]{slices.Clone(t.Shape), slices.Clone(t.Data)}
}
func finite[T scalar](t tensor[T]) error {
	data, _ := any(t.Data).([]float32)
	start := finiteBlocks(data)
	if start < 0 {
		return fmt.Errorf("nonfinite value")
	}
	for _, f := range data[start:] {
		if math.Float32bits(f)&0x7f800000 == 0x7f800000 {
			return fmt.Errorf("nonfinite value")
		}
	}
	return nil
}

type invalid string

func require(ok bool, msg string) {
	if !ok {
		panic(invalid(msg))
	}
}
func size(shape []int) int {
	n := 1
	for _, d := range shape {
		require(d > 0 && d <= (1<<30)/n, "invalid or oversized shape")
		n *= d
	}
	return n
}
func allocate[T scalar](shape []int, pool ...*workspace) tensor[T] {
	n := size(shape)
	var item T
	switch any(item).(type) {
	case float32:
		require(n <= math.MaxInt/4, "oversized FP32 tensor")
		if len(pool) > 0 && pool[0] != nil && n >= minBufferSize {
			return tensor[T]{shape, any(pool[0].take(n)).([]T)}
		}
	case int64:
		require(n <= math.MaxInt/8, "oversized INT64 tensor")
	}
	return tensor[T]{shape, make([]T, n)}
}

const minBufferSize = 512

type workspace struct {
	free     [16][]float32
	retained int
}

func (w *workspace) take(n int) []float32 {
	best := -1
	for j, d := range &w.free {
		if cap(d) >= n && (best < 0 || cap(d) < cap(w.free[best])) {
			best = j
			if cap(d) == n {
				break
			}
		}
	}
	if best < 0 {
		return make([]float32, n)
	}
	d := w.free[best]
	w.free[best] = nil
	w.retained -= cap(d)
	return d[:n]
}
