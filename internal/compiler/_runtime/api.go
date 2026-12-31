//go:build goexperiment.simd && amd64.v3 && !e5 && !minilm

package main

import (
	"context"
	"errors"
	"math"
)

type Candidate struct {
	ID   string
	Text string
}

type Result struct {
	ID    string
	Index int
	Score float64
}

type Reranker struct {
	pool     *Pool
	admitted chan struct{}
}

var ErrBusy = errors.New("reranker queue full")

func Open(weights, tokenizer string, workers, waiting int) (*Reranker, error) {
	if workers < 1 || waiting < 0 || waiting > math.MaxInt-workers {
		return nil, errors.New("invalid worker or queue size")
	}
	m, err := Load(weights)
	if err != nil {
		return nil, err
	}
	tok, err := TokenizerFrom(tokenizer)
	if err != nil {
		return nil, err
	}
	p, err := NewPool(m, tok, workers)
	if err != nil {
		return nil, err
	}
	return &Reranker{pool: p, admitted: make(chan struct{}, workers+waiting)}, nil
}

func (r *Reranker) Rerank(ctx context.Context, query string, candidates []Candidate) ([]Result, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(candidates) < 1 || len(candidates) > maxBatch {
		return nil, errors.New("expected 1 to 10 candidates")
	}
	select {
	case r.admitted <- struct{}{}:
		defer func() { <-r.admitted }()
	default:
		return nil, ErrBusy
	}
	docs := make([]string, len(candidates))
	for i, c := range candidates {
		docs[i] = c.Text
	}
	v, err := r.pool.Predict(ctx, Request{Query: query, Docs: docs})
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	out := make([]Result, len(candidates))
	for i, j := range v.Order {
		out[i] = Result{ID: candidates[j].ID, Index: j, Score: v.Scores[j]}
	}
	return out, nil
}
