//go:build goexperiment.simd && amd64.v3

package main

import (
	"cmp"
	"slices"
)

type Request struct {
	Query string
	Docs  []string
}

func padded(rows [][]int64, n int, pad int64) (ids, mask []int64, size int) {
	ids = make([]int64, n*len(rows))
	mask = make([]int64, len(ids))
	for i, row := range rows {
		for j := range n {
			idx := i*n + j
			if j < len(row) {
				ids[idx] = row[j]
				mask[idx] = 1
			} else {
				ids[idx] = pad
			}
		}
	}
	return ids, mask, n
}
func Rank(v []float32) []int {
	order := make([]int, len(v))
	for i := range v {
		order[i] = i
	}
	slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(v[b], v[a]) })
	return order
}
