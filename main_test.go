//go:build integration && !e5 && goexperiment.simd && (amd64.v3 || arm64)

package model

import (
	"bytes"
	"context"
	"encoding/json/v2"
	"errors"
	"math"
	"os"
	"os/exec"
	"slices"
	"strings"
	"testing"
)

func TestRerank(t *testing.T) {
	tok, err := TokenizerFrom(os.Getenv("TOKENIZER"))
	if err != nil {
		t.Fatal(err)
	}
	model, err := Load("out/model.bin")
	if err != nil {
		t.Fatal(err)
	}
	q := Request{"first", []string{"first", "second document", "first"}}
	var scratch Scratch
	result, err := predict(t.Context(), model, tok, &scratch, q)
	if err != nil {
		t.Fatal(err)
	}
	v := result.Logits
	if len(v) != 3 || len(result.Scores) != 3 || len(result.Order) != 3 || v[0] != v[2] || v[0] == v[1] || slices.Index(result.Order, 0) > slices.Index(result.Order, 2) {
		t.Fatal("unexpected ranking")
	}
	for i, doc := range q.Docs {
		single, err := predict(t.Context(), model, tok, &scratch, Request{q.Query, []string{doc}})
		if err != nil || !finite(v[i]) || !(math.Abs(float64(single.Logits[0]-v[i])) < 1e-5) || result.Scores[i] != Probability(v[i]) {
			t.Fatal("batch mismatch", i, err)
		}
	}
	if !slices.Equal(Rank([]float32{1, 2, 2}), []int{1, 2, 0}) {
		t.Fatal("unstable sort")
	}
	if len(tok.Pair("first", strings.Repeat(" document", 300))) != 256 {
		t.Fatal("truncation")
	}
	if _, err := predict(t.Context(), model, tok, &scratch, Request{}); err == nil {
		t.Fatal("empty request")
	}
	if _, err := predict(t.Context(), model, tok, &scratch, Request{Docs: make([]string, 11)}); err == nil {
		t.Fatal("oversized request")
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := predict(ctx, model, tok, &scratch, q); !errors.Is(err, context.Canceled) {
		t.Fatal("canceled request")
	}
	if _, err := model.RunTokens(t.Context(), &scratch, []int64{-1}, []int64{1}, 1); err == nil {
		t.Fatal("invalid token")
	}
	if _, err := Load("go.mod"); err == nil {
		t.Fatal("invalid weights")
	}
	if _, err := TokenizerFrom("go.mod"); err == nil {
		t.Fatal("invalid tokenizer")
	}
}

func TestQueryReuse(t *testing.T) {
	tok, err := TokenizerFrom(os.Getenv("TOKENIZER"))
	if err != nil {
		t.Fatal(err)
	}
	q := Request{strings.Repeat(" query", 200), []string{strings.Repeat(" document", 300), "short", strings.Repeat(" text", 90), "short"}}
	ids, mask, n := tok.batch(t.Context(), q)
	if n != 256 {
		t.Fatal("expected a truncated pair")
	}
	for i, doc := range q.Docs {
		single := tok.Pair(q.Query, doc)
		if !slices.Equal(ids[i*n:i*n+len(single)], single) {
			t.Fatal("query changed", i)
		}
		for j, m := range mask[i*n : (i+1)*n] {
			if (m == 1) != (j < len(single)) {
				t.Fatal("incorrect mask", i, j)
			}
		}
	}
	extra := func(count int) float64 {
		docs := make([]string, count)
		allocs := func(query string) float64 {
			return testing.AllocsPerRun(3, func() { tok.batch(t.Context(), Request{query, docs}) })
		}
		return allocs(q.Query) - allocs("")
	}
	single, ten := extra(1), extra(10)
	if ten > single+10 {
		t.Fatalf("extra query allocations for one and ten documents: %v, %v", single, ten)
	}
}

func TestReference(t *testing.T) {
	if os.Getenv("REFERENCE") != "1" {
		t.Skip("set REFERENCE=1 to compare against Python")
	}
	tok, err := TokenizerFrom(os.Getenv("TOKENIZER"))
	if err != nil {
		t.Fatal(err)
	}
	model, err := Load("out/model.bin")
	if err != nil {
		t.Fatal(err)
	}
	q := Request{"\u96e8\u306e\u65e5 \u306e\u904a\u3073\u5834", []string{
		"\u5c4b\u5185\u3067\u904a\u3079\u307e\u3059\u3002",
		"\u6674\u308c",
		strings.Repeat("\u5c0f\u96e8\u3067\u3059\u3002", 90),
	}}
	raw, err := json.Marshal(q)
	if err != nil {
		t.Fatal(err)
	}
	cmd := exec.CommandContext(t.Context(), "python", "reference.py")
	cmd.Stdin = bytes.NewReader(raw)
	cmd.Stderr = os.Stderr
	data, err := cmd.Output()
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		IDs, Mask []int64
		Logits    []float64
	}
	if err = json.Unmarshal(data, &ref); err != nil {
		t.Fatal(err)
	}
	ids, mask, _ := tok.batch(t.Context(), q)
	if !slices.Equal(ids, ref.IDs) || !slices.Equal(mask, ref.Mask) {
		t.Fatal("tokenization mismatch")
	}
	got, err := predict(t.Context(), model, tok, new(Scratch), q)
	if err != nil || len(got.Logits) != len(q.Docs) || len(ref.Logits) != len(q.Docs) {
		t.Fatal("invalid inference result", err)
	}
	for i, v := range ref.Logits {
		if math.IsInf(v, 0) || math.IsNaN(v) || !finite(got.Logits[i]) || math.Abs(float64(got.Logits[i])-v) > 1e-5+1e-4*math.Abs(v) {
			t.Fatal("logit mismatch", i)
		}
	}
}

func TestRotateBatch(t *testing.T) {
	spans := []int{2, 1, 3}
	freq := make([]float32, 32)
	for i := range freq {
		freq[i] = float32(i+1) / 31
	}
	q := make([]float32, 8*768)
	for i := range q {
		q[i] = float32(i%37 - 15)
	}
	want := slices.Clone(q)
	pos := 0
	for _, length := range spans {
		for j := range length {
			const scale = float32(0.3535533905932738)
			for h := 0; h < 512; h += 64 {
				for d, f := range freq {
					s, c := math.Sincos(float64(float32(j) * f))
					sin, cos := float32(s), float32(c)
					i := pos*768 + h + d
					a, b := q[i], q[i+32]
					want[i] = (float32(a*cos) - float32(b*sin)) * scale
					want[i+32] = float32(math.FMA(float64(b), float64(cos), float64(float32(a*sin)))) * scale
				}
			}
			pos++
		}
	}
	layer{freq: freq}.rotateBatch(q, spans)
	if !slices.Equal(q, want) {
		t.Fatal("incorrect packed positions")
	}
}

func TestLocalAttention(t *testing.T) {
	for _, n := range []int{1, 63, 64, 65, 66, 129, 130, 255, 256} {
		q := make([]float32, n*3*width)
		for i := range q {
			q[i] = float32(i%97-48) / 64
		}
		mask := make([]int64, n)
		for i := range mask {
			if i%7 != 0 && (n <= 65 || i >= 65) {
				mask[i] = 1
			}
		}
		y := make([]float32, n*width)
		attend(q, y, mask, false, true, false)
		for j := range n {
			for h := 0; h < width; h += headWidth {
				var sum, total, unmasked float64
				for k, m := range mask {
					value := float64(q[k*3*width+2*width+h])
					unmasked += value
					if m == 0 || k < j-64 || k > j+64 {
						continue
					}
					var dot float64
					for d := range headWidth {
						dot += float64(q[j*3*width+h+d]) * float64(q[k*3*width+width+h+d])
					}
					weight := math.Exp(dot)
					sum += value * weight
					total += weight
				}
				if total == 0 {
					sum, total = unmasked, float64(n)
				}
				got := y[j*width+h]
				if !(math.Abs(float64(got)-sum/total) < 1e-5) {
					t.Fatal(n, j, h, got, sum/total)
				}
			}
		}
	}
}

func TestGatedProjection(t *testing.T) {
	buf := make([]float32, 12*2048)
	for i := range buf {
		buf[i] = float32(i%31-15) / 10
	}
	want := make([]float32, len(buf)/2)
	for i := 0; i < len(want); i += lanes {
		j := i + i/1024*1024
		fastGelu(loadVec(buf[j:])).Mul(loadVec(buf[j+1024:])).Store(want[i:])
	}
	out := gated(buf)
	if !slices.Equal(out, want) || &out[0] != &buf[0] {
		t.Fatal("in-place gated projection")
	}
}

func TestRaw(t *testing.T) {
	m, err := Load("out/model.bin")
	if err != nil {
		t.Fatal(err)
	}
	checkRaw(t, m, Input{InputIds: tokens(1, 2, 3, 1, 2, 0), AttentionMask: tokens(1, 1, 1, 1, 1, 0)}, func(out Output) Tensor[float32] { return out.Logits }, []int{2, 1}, "")
}
