//go:build integration

package ranker

import (
	"context"
	"errors"
	"os"
	"slices"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"
)

func TestAdmission(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r, err := Open("../out/model.bin", os.Getenv("TOKENIZER"), 1, 1)
		if err != nil {
			t.Fatal(err)
		}
		p := r.pool
		scratch := <-p.free
		r.admitted <- struct{}{}
		call := func(ctx context.Context) error {
			_, err := r.Rerank(ctx, "q", []Candidate{{Text: "doc"}})
			return err
		}
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		done := make(chan error, 1)
		go func() { done <- call(ctx) }()
		synctest.Wait()
		if err := call(t.Context()); !errors.Is(err, ErrBusy) {
			t.Fatal(err)
		}
		cancel()
		if err := <-done; !errors.Is(err, context.Canceled) {
			t.Fatal(err)
		}
		ctx, stop := context.WithTimeout(t.Context(), time.Second)
		defer stop()
		if err := call(ctx); !errors.Is(err, context.DeadlineExceeded) {
			t.Fatal(err)
		}
		if len(r.admitted) != 1 {
			t.Fatal("leaked admission")
		}
		<-r.admitted
		p.free <- scratch
		if err := call(t.Context()); err != nil {
			t.Fatal(err)
		}
	})
}

func TestSharedReranker(t *testing.T) {
	r, err := Open("../out/model.bin", os.Getenv("TOKENIZER"), 4, 4)
	if err != nil {
		t.Fatal(err)
	}
	inputs := [][]Candidate{
		{{"a", "snow"}, {"b", "rain"}, {"c", "rain"}},
		{{"d", strings.Repeat(" sun", 150)}, {"e", strings.Repeat(" wind", 140)}},
	}
	queries := []string{"rain", "sun"}
	want := make([][]Result, len(inputs))
	for i, in := range inputs {
		want[i], err = r.Rerank(t.Context(), queries[i], in)
		if err != nil {
			t.Fatal(err)
		}
	}
	var wg sync.WaitGroup
	for j := range 8 {
		i := j % len(inputs)
		wg.Go(func() {
			got, err := r.Rerank(t.Context(), queries[i], inputs[i])
			if err != nil || !slices.Equal(got, want[i]) {
				t.Error(got, err)
			}
		})
	}
	wg.Wait()
	if len(r.admitted) != 0 || len(r.pool.free) != 4 {
		t.Fatal("leaked slot")
	}
}

func TestLegacyRun(t *testing.T) {
	m, err := Load("../out/model.bin")
	if err != nil {
		t.Fatal(err)
	}
	if _, err = m.Run(t.Context(), new(Scratch), []int64{1, 2}, []int64{1, 1}, 2); err != nil {
		t.Fatal(err)
	}
}
