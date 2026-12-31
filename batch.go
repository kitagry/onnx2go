//go:build goexperiment.simd && amd64.v3

package main

import (
	"cmp"
	"context"
	"slices"
	"time"
)

type Request struct {
	Query string
	Docs  []string
}

func (t *Tokenizer) batch(ctx context.Context, q Request) (ids, mask []int64, n int) {
	deadline, limited := ctx.Deadline()
	rows := make([][]int64, len(q.Docs))
	var query []int64
	for i, d := range q.Docs {
		if ctx.Err() != nil || limited && !time.Now().Before(deadline) {
			return nil, nil, 0
		}
		if i == 0 {
			query = t.encode(q.Query)
		}
		rows[i] = pair(query, t.encode(d))
		n = max(n, len(rows[i]))
	}
	ids = make([]int64, n*len(rows))
	mask = make([]int64, len(ids))
	for i, row := range rows {
		for j := range n {
			idx := i*n + j
			if j < len(row) {
				ids[idx] = row[j]
				mask[idx] = 1
			} else {
				ids[idx] = 3
			}
		}
	}
	return
}
func Rank(v []float32) []int {
	order := make([]int, len(v))
	for i := range v {
		order[i] = i
	}
	slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(v[b], v[a]) })
	return order
}
