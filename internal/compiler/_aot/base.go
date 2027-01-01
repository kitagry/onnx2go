package model

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"slices"
)

type Tensor struct {
	Shape []int
	Data  []float32
}
type Program struct{ weights []Tensor }

func Load(path string) (Program, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return Program{}, err
	}
	if fmt.Sprintf("%x", sha256.Sum256(raw)) != checksum {
		return Program{}, fmt.Errorf("weight checksum")
	}
	data := make([]float32, len(raw)/4)
	for i := range data {
		data[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
	}
	return weights(data), nil
}
func validate(t Tensor, dims []int, symbols map[int]int) error {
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
func output(t Tensor) Tensor { return Tensor{slices.Clone(t.Shape), slices.Clone(t.Data)} }
func finite(t Tensor) error {
	for _, f := range t.Data {
		if math.Float32bits(f)&0x7f800000 == 0x7f800000 {
			return fmt.Errorf("nonfinite value")
		}
	}
	return nil
}
