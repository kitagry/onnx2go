//go:build amd64.v3 && !amd64.v4

package model

import (
	"slices"
	"testing"
)

func TestProjectionDispatch(t *testing.T) {
	for _, tc := range []struct {
		name          string
		k, n          int
		run, fallback func([]float32, []float32, []float32, []float32)
	}{
		{"qkv", width, 3 * width, qkv, qkvAVX2},
		{"proj", width, width, proj, projAVX2},
		{"wi", width, 8 * width, wi, wiAVX2},
		{"wo", 4 * width, width, wo, woAVX2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			values := func(n int) []float32 {
				a := make([]float32, n)
				for i := range a {
					a[i] = float32((i*13)%101-50) / 37
				}
				return a
			}
			w := values(tc.k * tc.n)
			for _, rows := range []int{4, 8, 12, 32} {
				x, r := values(rows*tc.k), values(rows*tc.n)
				got, want := make([]float32, len(r)), make([]float32, len(r))
				tc.fallback(x, w, r, want)
				tc.run(x, w, r, got)
				if !slices.Equal(got, want) {
					t.Errorf("%d rows differ from AVX2", rows)
				}
			}
		})
	}
}
