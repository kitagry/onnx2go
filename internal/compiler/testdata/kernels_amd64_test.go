//go:build amd64.v3 && !amd64.v4

package model

import (
	"simd/archsimd"
	"slices"
	"testing"
)

func TestProjectionDispatch(t *testing.T) {
	for _, tc := range []struct {
		name                  string
		k, n                  int
		run, fallback, paired func([]float32, []float32, []float32, []float32)
	}{
		{"qkv", width, 3 * width, qkv, qkvAVX2, nil},
		{"proj", width, width, proj, projAVX2, nil},
		{"wi", width, expansion * width, wi, wiAVX2, wiAVX512},
		{"wo", expansion * width / 2, width, wo, woAVX2, woAVX512},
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
			for _, rows := range []int{4, 8, 12, 16, 20, 24, 32, 124} {
				x, r := values(rows*tc.k), values(rows*tc.n)
				got, want := make([]float32, len(r)), make([]float32, len(r))
				if tc.name == "wi" || tc.name == "qkv" {
					r = nil
				}
				tc.fallback(x, w, r, want)
				if tc.paired != nil && archsimd.X86.AVX512() {
					count := rows - 2
					tc.paired(x[:count*tc.k], w, r, got[:count*tc.n])
					if !slices.Equal(got[:count*tc.n], want[:count*tc.n]) {
						t.Fatalf("%d paired rows differ from AVX2", count)
					}
					clear(got)
				}
				tc.run(x, w, r, got)
				if !slices.Equal(got, want) {
					t.Errorf("%d rows differ from AVX2", rows)
				}
			}
		})
	}
}
