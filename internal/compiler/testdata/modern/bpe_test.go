package model

import (
	"context"
	"errors"
	"os"
	"slices"
	"strings"
	"sync"
	"testing"
)

func loadTokenizer(t testing.TB) *Tokenizer {
	t.Helper()
	path := os.Getenv("MODERNBERT_TOKENIZER")
	if path == "" {
		t.Skip("set MODERNBERT_TOKENIZER")
	}
	tokenizer, err := TokenizerFrom(path)
	if err != nil {
		t.Fatal(err)
	}
	return tokenizer
}

func TestBPE(t *testing.T) {
	tokenizer := loadTokenizer(t)
	if _, err := TokenizerFrom("bpe.go"); err == nil || err.Error() != "unsupported tokenizer" {
		t.Fatal(err)
	}
	input, err := tokenizer.Tokenize(t.Context(), []string{"hello", "e\u0301", "", "[MASK][PAD]"})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(input.InputIds.Data, []int64{
		50281, 25521, 50282, 50283,
		50281, 860, 50282, 50283,
		50281, 50282, 50283, 50283,
		50281, 50284, 50283, 50282,
	}) || !slices.Equal(input.AttentionMask.Data, []int64{1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1}) {
		t.Fatal(input)
	}
	if out, err := tokenizer.Tokenize(t.Context(), []string{strings.Repeat(" a", 8190)}); err != nil || len(out.InputIds.Data) != 8192 {
		t.Fatalf("maximum length: %v", err)
	}
	for _, bad := range [][]string{nil, make([]string, 11), {"\xff"}, {strings.Repeat(" a", 8191)}} {
		if _, err := tokenizer.Tokenize(t.Context(), bad); err == nil {
			t.Fatal("accepted invalid input")
		}
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := tokenizer.Tokenize(ctx, []string{"hello"}); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}

func TestSharedModern(t *testing.T) {
	tokenizer := loadTokenizer(t)
	m, err := Load("out/modern.bin")
	if err != nil {
		t.Fatal(err)
	}
	texts := []string{"hello", "[MASK]", "こんにちは世界！", ""}
	run := func(s string) []float32 {
		in, err := tokenizer.Tokenize(t.Context(), []string{s})
		if err != nil {
			t.Error(err)
			return nil
		}
		out, err := m.Run(t.Context(), in)
		if err != nil {
			t.Error(err)
			return nil
		}
		return out.Logits.Data
	}
	expected := make([][]float32, len(texts))
	for i, s := range texts {
		expected[i] = run(s)
	}
	var group sync.WaitGroup
	for i := range 8 {
		group.Go(func() {
			j := i % len(texts)
			if !slices.Equal(run(texts[j]), expected[j]) {
				t.Errorf("worker %d", i)
			}
		})
	}
	group.Wait()
}

func TestCombiningSequence(t *testing.T) {
	tok := loadTokenizer(t)
	for _, n := range []int{29, 30, 31, 60, 61} {
		in, err := tok.Tokenize(t.Context(), []string{"a" + strings.Repeat("\u0301", n) + "\u0323"})
		if err != nil {
			t.Fatal(err)
		}
		want := []int64{50281, 30110}
		for range n {
			want = append(want, 136, 212)
		}
		want = append(want, 50282)
		if !slices.Equal(in.InputIds.Data, want) {
			t.Errorf("%d marks: %v", n, in.InputIds.Data[:3])
		}
	}
}

func TestNormalizedInputAllocations(t *testing.T) {
	for _, s := range []string{"The capital of France is [MASK].", strings.Repeat("こんにちは", 100)} {
		if n := testing.AllocsPerRun(50, func() {
			if tokenizerNFC(s) != s {
				t.Fatal("changed normalized input")
			}
		}); n != 0 {
			t.Errorf("%g allocs", n)
		}
	}
}

func TestTokenizerUnicodeVersion(t *testing.T) {
	tok := loadTokenizer(t)
	in, err := tok.Tokenize(t.Context(), []string{"\u0628\u08ca\u064e"})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(in.InputIds.Data, []int64{50281, 13621, 156, 98, 221, 37926, 50282}) {
		t.Fatal(in.InputIds.Data)
	}
}

func TestRawSpecialTokens(t *testing.T) {
	tok := loadTokenizer(t)
	texts := []string{"[MASK]", "[MASK][MASK]", "[MASK][MASK]", "a \t[MASK] [MASK]", "a \t[MASK] [MASK]", "[UNK][UNK]"}
	in, err := tok.Tokenize(t.Context(), texts)
	if err != nil {
		t.Fatal(err)
	}
	ids := []int64{
		50281, 60, 18690, 62, 50282, 50283, 50283, 50283, 50283,
		50281, 50284, 60, 18690, 62, 50282, 50283, 50283, 50283,
		50281, 60, 18690, 62, 50284, 50282, 50283, 50283, 50283,
		50281, 66, 50284, 544, 18690, 62, 50282, 50283, 50283,
		50281, 66, 209, 186, 60, 18690, 62, 50284, 50282,
		50281, 60, 4037, 44, 62, 50280, 50282, 50283, 50283,
	}
	mask := make([]int64, len(ids))
	for i, n := range []int{5, 6, 6, 7, 9, 7} {
		for j := range n {
			mask[i*9+j] = 1
		}
	}
	if !slices.Equal(in.InputIds.Data, ids) || !slices.Equal(in.AttentionMask.Data, mask) {
		t.Fatal(in)
	}
}
