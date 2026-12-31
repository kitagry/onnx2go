package main

import (
	"context"
	"encoding/json/v2"
	"fmt"
	"log"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"time"

	"model/ranker"
)

type response struct {
	Hits     []ranker.Candidate
	Fallback bool
}

func searchHandler(r *ranker.Reranker, budget time.Duration, lookup func(context.Context, string) []ranker.Candidate) http.HandlerFunc {
	return func(w http.ResponseWriter, req *http.Request) {
		q := req.URL.Query().Get("q")
		hits := lookup(req.Context(), q)
		result := response{Hits: hits}
		if len(hits) > 1 {
			ctx, cancel := context.WithTimeout(req.Context(), budget)
			order, err := r.Rerank(ctx, q, hits[:min(3, len(hits))])
			cancel()
			if err != nil {
				result.Fallback = true
			} else {
				result.Hits = slices.Clone(hits)
				for i, item := range order {
					result.Hits[i] = hits[item.Index]
				}
			}
		}
		w.Header().Set("Content-Type", "application/json")
		if err := json.MarshalWrite(w, result); err != nil {
			log.Print(err)
		}
	}
}

func main() {
	r, err := ranker.Open("../../rank/out/model.bin", os.Getenv("TOKENIZER"), 2, 6)
	if err != nil {
		log.Fatal(err)
	}
	h := searchHandler(r, 100*time.Millisecond, func(context.Context, string) []ranker.Candidate {
		return []ranker.Candidate{{ID: "a", Text: "猫"}, {ID: "b", Text: "雨具"}, {ID: "c", Text: "雪"}, {ID: "d", Text: "雨"}}
	})
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("GET", "/?q=雨", nil))
	fmt.Println(w.Body.String())
}
