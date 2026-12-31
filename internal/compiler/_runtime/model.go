//go:build goexperiment.simd && amd64.v3

package main

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"os"
	"unsafe"
)

type Scratch struct{ buf []float32 }

func Load(path string) (*Model, error) {
	f, e := os.Open(path)
	if e != nil {
		return nil, e
	}
	defer f.Close()
	st, e := f.Stat()
	if e != nil {
		return nil, e
	}
	if st.Size() != 4*count {
		return nil, errors.New("weight length")
	}
	w := make([]float32, count)
	raw := unsafe.Slice((*byte)(unsafe.Pointer(&w[0])), 4*count)
	if _, e = io.ReadFull(f, raw); e != nil {
		return nil, e
	}
	if fmt.Sprintf("%x", sha256.Sum256(raw)) != checksum {
		return nil, errors.New("weight checksum")
	}
	return bind(w), nil
}
func layout(mask []int64, n int) ([]int, int) {
	spans := make([]int, len(mask)/n)
	total := 0
	for b := range spans {
		size := n
		if mask[b*n] == 1 {
			for size > 1 && mask[b*n+size-1] == 0 {
				size--
			}
		}
		spans[b] = size
		total += size
	}
	return spans, total
}

func (s *Scratch) space(r int) []float32 {
	size := (3 + expansion + extra) * r
	if cap(s.buf) < size {
		s.buf = make([]float32, size)
	}
	buf := s.buf[:size]
	clear(buf[:r])
	return buf
}
