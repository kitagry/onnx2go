package model

import (
	"context"
	"math"
	"os"
	"slices"
	"strings"
	"testing"
)

func TestStaticTokens(t *testing.T) {
	tok, err := TokenizerFrom(os.Getenv("STATIC_TOKENIZER"))
	if err != nil {
		t.Fatal(err)
	}
	marks := strings.Repeat("\u0334", 31)
	for text, want := range map[string][]int{
		"🍣<UNK><s>":                          {32462, 3, 0},
		"<s>🍣<UNK>":                          {0, 32462, 3},
		"<s>🍣<UNK><s>":                       {0, 32462, 3, 0},
		"<unk><unk>":                         {3, 3},
		"🍣<unk>🍣":                            {32462, 3, 3, 32462, 3},
		"東京東京":                               {32462, 239, 239},
		"🍣<UNK>猫":                            {32462, 3, 3542},
		"🍣<unk>猫":                            {32462, 3, 3, 32462, 3542},
		"<unk><UNK>🍣<unk>":                   {3, 32462, 3, 3},
		"🍣<UNK> <UNK>猫":                      {32462, 3, 32462, 3, 3542},
		"🍣＜ｕｎｋ＞猫":                            {32462, 3, 3542},
		"か" + marks + "\u3099":               {32462, 12, 3},
		"か" + marks + "\u034f\u3099":         {32462, 94, 3},
		"か\x01" + marks + "\u3099":           {32462, 12, 3},
		"か\t" + marks + "\u3099":             {32462, 94, 32462, 3},
		"か\u0898\u3099":                      {32462, 94, 3},
		"ｶ" + marks + "ﾞ":                    {32462, 428, 3},
		"東か" + marks + "\u3099京":             {32462, 173, 12, 3, 1749},
		"A[unused65]か" + marks + "\u3099<s>": {32462, 90, 32767, 32462, 12, 3, 0},
		"＜ｓ＞か" + marks + "\u3099":            {32462, 0, 12, 3},
		"<\x01s>":                            {32462, 0},
		"":                                   {},
		"A🅬🯰Z":                               {32462, 90, 3, 495},
		"㋿":                                  {32462, 3},
		"㍻":                                  {32462, 223},
		"令和":                                 {32462, 2124},
		"明治㍻㋿元年":                             {32462, 348, 223, 3, 2248},
		"㋿㋿":                                 {32462, 3},
		"A㋿㍻猫":                               {32462, 90, 3, 223, 3542},
		"東京":                                 {32462, 239},
		"Go 1.27で検索":                         {32462, 1314, 32462, 31, 70, 358, 10, 7338},
		"\tA\nB":                             {32462, 90, 32462, 120},
		"İ":                                  {32462, 245, 32097},
		"a\u200bb":                           {32462, 90, 32462, 120},
		"\x01ab":                             {32462, 2528},
		"A\rB":                               {32462, 90, 32462, 120},
		"[unused65]猫":                        {32767, 32462, 3542},
		"<mask>":                             {32701},
		"ｶﾀｶﾅ":                               {32462, 16473},
		"<s>":                                {0},
	} {
		if got := tok.Encode(text); !slices.Equal(got, want) {
			t.Errorf("%q: %v, want %v", text, got, want)
		}
	}
}

func TestStaticRun(t *testing.T) {
	m, err := Load("weights.bin")
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	input := func(ids, mask []int64, b, n int) Input {
		return Input{Tensor[int64]{[]int{b, n}, ids}, Tensor[int64]{[]int{b, n}, mask}}
	}
	for _, in := range []Input{
		input(nil, nil, 0, 0),
		input(nil, nil, math.MaxInt, 0),
		input(nil, nil, 2, math.MaxInt),
		input([]int64{-1}, []int64{1}, 1, 1),
		input([]int64{32768}, []int64{1}, 1, 1),
		input([]int64{0}, []int64{2}, 1, 1),
		input([]int64{0}, nil, 1, 1),
	} {
		if _, err := m.Run(ctx, in); err == nil {
			t.Errorf("accepted %v", in)
		}
	}
	out, err := m.Run(ctx, input(nil, nil, 1, 0))
	if err != nil || !slices.Equal(out.SentenceEmbedding.Shape, []int{1, 1024}) || !slices.Equal(out.SentenceEmbedding.Data, make([]float32, 1024)) {
		t.Fatal("empty row", err)
	}
	sparse, err := m.Run(ctx, input([]int64{32462, 1, 3542, 1, 1, 1}, []int64{1, 0, 1, 0, 0, 0}, 2, 3))
	if err != nil {
		t.Fatal(err)
	}
	dense, err := m.Run(ctx, input([]int64{32462, 3542}, []int64{1, 1}, 1, 2))
	if err != nil || !slices.Equal(sparse.SentenceEmbedding.Data[:1024], dense.SentenceEmbedding.Data) || !slices.Equal(sparse.SentenceEmbedding.Data[1024:], out.SentenceEmbedding.Data) {
		t.Fatal("non-contiguous mask", err)
	}
	ctx, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := m.Run(ctx, input(nil, nil, 1, 0)); err != context.Canceled {
		t.Error(err)
	}
}

func TestStaticBatch(t *testing.T) {
	tok, err := TokenizerFrom(os.Getenv("STATIC_TOKENIZER"))
	if err != nil {
		t.Fatal(err)
	}
	m, err := Load("weights.bin")
	if err != nil {
		t.Fatal(err)
	}
	texts := []string{"猫", "", "犬"}
	input, err := tok.Batch(texts)
	if err != nil || !slices.Equal(input.InputIds.Data, []int64{32462, 3542, 1, 1, 32462, 1900}) || !slices.Equal(input.AttentionMask.Data, []int64{1, 1, 0, 0, 1, 1}) {
		t.Fatal(input, err)
	}
	ctx := t.Context()
	want, err := m.Run(ctx, input)
	if err != nil {
		t.Fatal(err)
	}
	q := Request{"猫", []string{"", "犬"}}
	reference, err := m.Search(ctx, tok, q)
	if err != nil {
		t.Fatal(err)
	}
	for range 8 {
		t.Run("shared", func(t *testing.T) {
			t.Parallel()
			res, err := m.Search(ctx, tok, q)
			if err != nil || !slices.Equal(res.Order, reference.Order) || !slices.Equal(res.Scores, reference.Scores) {
				t.Fatal("shared search mismatch", err)
			}
			got, err := tok.Batch(texts)
			if err != nil {
				t.Fatal(err)
			}
			out, err := m.Run(ctx, got)
			if err != nil || !slices.Equal(out.SentenceEmbedding.Data, want.SentenceEmbedding.Data) {
				t.Fatal("shared result mismatch", err)
			}
		})
	}
}

func TestStaticSearch(t *testing.T) {
	tok, err := TokenizerFrom(os.Getenv("STATIC_TOKENIZER"))
	if err != nil {
		t.Fatal(err)
	}
	m, err := Load("weights.bin")
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		query  string
		order  []int
		scores []float32
	}{
		{"猫の写真", []int{1, 0, 2}, []float32{0.011237389, 0.86538422, -0.038707502}},
		{"", []int{0, 1, 2}, []float32{0, 0, 0}},
	} {
		got, err := m.Search(t.Context(), tok, Request{tc.query, []string{"犬", "写真を撮る猫", "ラーメン"}})
		if err != nil || !slices.Equal(got.Order, tc.order) || len(got.Embeddings) != 4 || len(got.Scores) != 3 {
			t.Fatal(got.Order, err)
		}
		for i, want := range tc.scores {
			if !(math.Abs(float64(got.Scores[i]-want)) <= 1e-5+1e-4*math.Abs(float64(want))) {
				t.Error(got.Scores)
			}
		}
	}
}

func BenchmarkStatic(b *testing.B) {
	tok, err := TokenizerFrom(os.Getenv("STATIC_TOKENIZER"))
	if err != nil {
		b.Fatal(err)
	}
	m, err := Load("weights.bin")
	if err != nil {
		b.Fatal(err)
	}
	q := Request{"猫の写真", []string{"犬", "写真を撮る猫", "ラーメン"}}
	ctx := b.Context()
	b.Run("Search", func(b *testing.B) {
		for b.Loop() {
			if _, err := m.Search(ctx, tok, q); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("Shared", func(b *testing.B) {
		b.RunParallel(func(pb *testing.PB) {
			for pb.Next() {
				if _, err := m.Search(ctx, tok, q); err != nil {
					b.Error(err)
					return
				}
			}
		})
	})
}
