package main

import (
	"context"
	"encoding/json/v2"
	"errors"
	"net/http/httptest"
	"os"
	"slices"
	"testing"
	"time"

	"model/rerank"
)

const weights = "../../rank/out/model.bin"

func TestRerank(t *testing.T) {
	tok := os.Getenv("TOKENIZER")
	for _, limits := range [][2]int{{0, 0}, {1, -1}} {
		if _, err := rerank.Open(weights, tok, limits[0], limits[1]); err == nil {
			t.Fatal("invalid limits")
		}
	}
	for _, paths := range [][2]string{{"", tok}, {weights, ""}} {
		if _, err := rerank.Open(paths[0], paths[1], 1, 0); err == nil {
			t.Fatal("missing file")
		}
	}
	r, err := rerank.Open(weights, tok, 1, 0)
	if err != nil {
		t.Fatal(err)
	}
	candidates := []rerank.Candidate{{ID: "a", Text: "猫"}, {ID: "b", Text: "雨具"}, {ID: "c", Text: "猫"}}
	original := slices.Clone(candidates)
	got, err := r.Rerank(t.Context(), "雨", candidates)
	if err != nil || len(got) != 3 || !slices.Equal(original, candidates) {
		t.Fatal(got, err)
	}
	for i, j := range []int{1, 0, 2} {
		if got[i].Index != j || got[i].ID != original[j].ID || !(got[i].Score > 0 && got[i].Score < 1) {
			t.Fatal(got)
		}
	}
	if !(got[0].Score > got[1].Score && got[1].Score == got[2].Score) {
		t.Fatal(got)
	}
	for _, in := range [][]rerank.Candidate{nil, make([]rerank.Candidate, 11)} {
		if _, err := r.Rerank(t.Context(), "雨", in); err == nil {
			t.Fatal("invalid count")
		}
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := r.Rerank(ctx, "雨", candidates); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}

func TestHandler(t *testing.T) {
	r, err := rerank.Open(weights, os.Getenv("TOKENIZER"), 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	hits := []rerank.Candidate{{ID: "a", Text: "猫"}, {ID: "b", Text: "雨具"}, {ID: "c", Text: "雪"}, {ID: "d", Text: "雨"}}
	original := slices.Clone(hits)
	h := searchHandler(r, 10*time.Second, func(ctx context.Context, q string) []rerank.Candidate { return hits })
	for _, canceled := range []bool{false, true} {
		ctx, cancel := context.WithCancel(t.Context())
		if canceled {
			cancel()
		}
		req := httptest.NewRequestWithContext(ctx, "GET", "/?q=雨", nil)
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		cancel()
		var got response
		if err := json.Unmarshal(w.Body.Bytes(), &got); err != nil {
			t.Fatal(err)
		}
		want := []rerank.Candidate{original[1], original[2], original[0], original[3]}
		if canceled {
			want = original
		}
		if got.Fallback != canceled || !slices.Equal(got.Hits, want) || !slices.Equal(hits, original) {
			t.Fatal(got)
		}
	}
}
