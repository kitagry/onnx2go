//go:build goexperiment.simd && amd64.v3

package main

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"os"
	"runtime"
	"sync"
	"unsafe"
)

type Scratch struct {
	buf   []float32
	slots int
}

func (s *Scratch) parallelism(rows int) int {
	return max(1, min(4, rows/64, runtime.GOMAXPROCS(0)/max(1, s.slots)))
}

func parallel(workers, count int, fn func(int, int)) {
	var group sync.WaitGroup
	var failures [4]any
	run := func(i int) {
		defer func() { failures[i] = recover() }()
		fn(i*count/workers, (i+1)*count/workers)
	}
	for i := 1; i < workers; i++ {
		group.Go(func() { run(i) })
	}
	run(0)
	group.Wait()
	for _, failure := range failures {
		if failure != nil {
			panic(failure)
		}
	}
}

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
	size := (3 + expansion) * r
	if cap(s.buf) < size {
		capacity := size
		const block = (3 + expansion) * maxLength * width
		if s.slots > 0 && size > block {
			capacity = (size + block - 1) / block * block
		}
		s.buf = make([]float32, capacity)
	}
	buf := s.buf[:size]
	clear(buf[:r])
	return buf
}

func (l *layer) projectRows(workers int, x, z, q []float32) {
	if workers == 1 {
		l.project(x, z, q)
		return
	}
	parallel(workers, len(x)/(4*width), func(lo, hi int) {
		a, b := lo*4*width, hi*4*width
		l.project(x[a:b], z[a:b], q[3*a:3*b])
	})
}

func (l *layer) feedRows(ctx context.Context, workers int, x, z, y, q []float32) {
	if workers == 1 {
		l.feedForward(ctx, x, z, y, q)
		return
	}
	parallel(workers, len(x)/(4*width), func(lo, hi int) {
		a, b := lo*4*width, hi*4*width
		l.feedForward(ctx, x[a:b], z[a:b], y[a:b], q[expansion*a:expansion*b])
	})
}
