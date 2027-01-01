package model

import (
	"slices"
	"testing"
)

func TestBatchAttention(t *testing.T) {
	const n = 131
	spans := []int{n, 1, 69}
	mask := make([]int64, n*len(spans))
	q := make([]float32, len(mask)*3*width)
	for i := range q {
		q[i] = float32(i%73-36) / 64
	}
	for i := range mask {
		if i%5 != 2 {
			mask[i] = 1
		}
	}
	for _, last := range []bool{false, true} {
		for _, local := range []bool{false, true} {
			want := make([]float32, len(mask)*width)
			pos := 0
			for b, size := range spans {
				dst := pos
				if last {
					dst = b
				}
				attend(q[pos*3*width:], want[dst*width:], mask[b*n:b*n+size], last, local, false)
				pos += size
			}
			for workers := 1; workers <= 4; workers++ {
				got := make([]float32, len(want))
				batchAttention(t.Context(), workers, q, got, mask, n, spans, last, local)
				if !slices.Equal(got, want) {
					t.Fatalf("workers=%d local=%t last=%t", workers, local, last)
				}
			}
		}
	}
}
