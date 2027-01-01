//go:build integration && goexperiment.simd && (amd64.v3 || arm64)

package model

import (
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
)

type cancelDuringRun struct {
	context.Context
	scratch *Scratch
	cancel  context.CancelFunc
}

func (c cancelDuringRun) Err() error {
	if len(c.scratch.buf) > 0 {
		c.cancel()
	}
	return c.Context.Err()
}

func TestPool(t *testing.T) {
	files, err := filepath.Glob("out/*.bin")
	if err != nil || len(files) != 1 {
		t.Fatal("expected one generated weight file", files, err)
	}
	weights := files[0]
	tokenizer := "TOKENIZER"
	if name := strings.TrimSuffix(filepath.Base(weights), ".bin"); name != "model" {
		tokenizer = strings.ToUpper(name) + "_TOKENIZER"
	}
	model, err := Load(weights)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := TokenizerFrom(os.Getenv(tokenizer))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := NewPool(model, tok, 0); err == nil {
		t.Fatal("zero workers")
	}
	p, err := NewPool(model, tok, 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(p.free) != 2 || cap(p.free) != 2 {
		t.Fatal("worker count")
	}
	inputs := []Request{{"rain", []string{"rain", "sun", "rain"}}, {"books", []string{"fiction"}}, {"wind", []string{"sea", "mountain"}}}
	want := make([]Response, len(inputs))
	for i, q := range inputs {
		want[i], err = predict(t.Context(), model, tok, new(Scratch), q)
		if err != nil {
			t.Fatal(err)
		}
	}
	synctest.Test(t, func(t *testing.T) {
		p, err := NewPool(model, tok, 2)
		if err != nil {
			t.Fatal(err)
		}
		a, b := <-p.free, <-p.free
		if a == b {
			t.Fatal("shared scratch")
		}
		ctx, cancel := context.WithCancel(t.Context())
		done := make(chan error, 1)
		go func() { _, err := p.Predict(ctx, inputs[0]); done <- err }()
		synctest.Wait()
		if len(done) != 0 {
			t.Fatal("exceeded limit")
		}
		cancel()
		if err := <-done; !errors.Is(err, context.Canceled) {
			t.Fatal(err)
		}
		p.free <- a
		p.free <- b
	})
	if _, err = p.Predict(t.Context(), Request{}); err == nil || len(p.free) != 2 {
		t.Fatal("invalid request", err)
	}
	canceled, stop := context.WithCancel(t.Context())
	stop()
	if _, err := p.Predict(canceled, Request{}); !errors.Is(err, context.Canceled) || len(p.free) != 2 {
		t.Fatal("canceled request", err)
	}
	single, err := NewPool(model, tok, 1)
	if err != nil {
		t.Fatal(err)
	}
	scratch := <-single.free
	single.free <- scratch
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	if _, err := single.Predict(cancelDuringRun{ctx, scratch, cancel}, inputs[0]); !errors.Is(err, context.Canceled) || len(scratch.buf) == 0 || len(single.free) != 1 || <-single.free != scratch {
		t.Fatal("inference cancellation", err)
	}
	single.free <- scratch
	if result, err := single.Predict(t.Context(), inputs[0]); err != nil || !reflect.DeepEqual(result, want[0]) {
		t.Fatal("reuse after cancellation", err)
	}
	var wg sync.WaitGroup
	got := make([]Response, 9)
	for i := range got {
		wg.Go(func() {
			result, e := p.Predict(t.Context(), inputs[i%len(inputs)])
			if e != nil {
				t.Error(e)
			}
			got[i] = result
		})
	}
	wg.Wait()
	for i, v := range got {
		if !reflect.DeepEqual(v, want[i%len(inputs)]) {
			t.Fatal("response changed", i)
		}
	}
	if len(p.free) != 2 {
		t.Fatal("worker leak")
	}
}

func TestNormalizeInPlace(t *testing.T) {
	scale, bias := make([]float32, width), make([]float32, width)
	for i := range scale {
		scale[i] = float32(i%7-3) / 5
		bias[i] = float32(i%11-5) / 7
	}
	for _, b := range [][]float32{nil, bias} {
		x := make([]float32, 3*width)
		for i := range x {
			x[i] = float32(i%17-8) / 11
		}
		want := make([]float32, len(x))
		for i := 0; i < len(x); i += width {
			var mean, sq float32
			for _, v := range x[i : i+width] {
				mean += v
			}
			mean /= width
			for _, v := range x[i : i+width] {
				d := v - mean
				sq += d * d
			}
			den := float32(math.Sqrt(float64(sq/width + epsilon)))
			for j, v := range x[i : i+width] {
				want[i+j] = float32((v - mean) / den * scale[j])
				if b != nil {
					want[i+j] += b[j]
				}
			}
		}
		normalize(x, scale, b, x)
		if !reflect.DeepEqual(x, want) {
			t.Fatal("normalization mismatch")
		}
	}
}

func TestParallelInference(t *testing.T) {
	old := runtime.GOMAXPROCS(4)
	defer runtime.GOMAXPROCS(old)
	files, err := filepath.Glob("out/*.bin")
	if err != nil || len(files) != 1 {
		t.Fatal(err)
	}
	m, err := Load(files[0])
	if err != nil {
		t.Fatal(err)
	}
	n := 127
	ids, mask := make([]int64, n*3), make([]int64, n*3)
	for i := range ids {
		ids[i] = int64(i % 80)
		if i%11 != 1 {
			mask[i] = 1
		}
	}
	var want []float32
	for _, slots := range []int{4, 2, 1, 8} {
		p, err := NewPool(m, new(Tokenizer), slots)
		if err != nil {
			t.Fatal(err)
		}
		s := <-p.free
		if got := s.parallelism(len(ids)); got != max(1, 4/slots) || s.parallelism(4) != 1 {
			t.Fatal(slots, got)
		}
		got, err := m.RunTokens(t.Context(), s, ids, mask, n)
		if err != nil {
			t.Fatal(err)
		}
		if want == nil {
			want = got
		} else if !reflect.DeepEqual(got, want) {
			t.Fatal("parallel output", slots)
		}
	}
}

func TestParallelPanic(t *testing.T) {
	var done [4]bool
	defer func() {
		if recover() != "worker" || done != [4]bool{true, true, true, true} {
			t.Fatal("workers must finish before panic propagation")
		}
	}()
	parallel(4, 4, func(i, _ int) {
		done[i] = true
		if i == 2 {
			panic("worker")
		}
	})
}

func TestPooledScratchGrowth(t *testing.T) {
	const block = maxLength * width * (3 + expansion)
	var direct Scratch
	direct.space((maxLength + 4) * width)
	if cap(direct.buf) != (maxLength+4)*width*(3+expansion) {
		t.Fatal("unexpected spare capacity for direct inference")
	}
	s := Scratch{slots: 4}
	s.space(4 * width)
	if cap(s.buf) != 4*width*(3+expansion) {
		t.Fatal("unexpected spare capacity for a short batch")
	}
	s.space((maxLength + 4) * width)
	want := 2 * maxLength * width
	buf := s.buf
	if got := s.space(want); &got[0] != &buf[0] || len(got) != 2*block || cap(got) != 2*block {
		t.Fatal("reallocated within the same sequence capacity")
	}
}

func TestPackedValues(t *testing.T) {
	var values [3][headWidth]float32
	for i := range values {
		for j := range values[i] {
			values[i][j] = float32(i*headWidth + j)
		}
	}
	var got [headWidth]float32
	vectorAV(values[1:], []float32{.25, .75}, got[:])
	for j, v := range got {
		if want := values[1][j]*.25 + values[2][j]*.75; v != want {
			t.Fatal(j, v, want)
		}
	}
}
