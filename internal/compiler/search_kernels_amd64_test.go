//go:build amd64.v3

package compiler

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func TestSearchProjectionDispatch(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "kernels.go")
	if err := os.WriteFile(file, kernels(384, 32, 8, true, false), 0600); err != nil {
		t.Fatal(err)
	}
	test := filepath.Join(dir, "kernels_test.go")
	if err := os.WriteFile(test, []byte(`package main

import (
	"simd/archsimd"
	"slices"
	"testing"
)

const headWidth = 32

func TestProjections(t *testing.T) {
	if exactRows() != archsimd.X86.AVX512() {
		t.Fatal("row dispatch disagrees with projection dispatch")
	}
	values := func(n int) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(i*13%101-50) / 37
		}
		return x
	}
	for _, tc := range []struct {
		name          string
		k, n          int
		run, fallback func([]float32, []float32, []float32, []float32)
	}{
		{"qkv", 384, 1152, qkv, qkvAVX2},
		{"proj", 384, 384, proj, projAVX2},
		{"wi", 384, 1536, wi, wiAVX2},
		{"wo", 1536, 384, wo, woAVX2},
	} {
		w := values(tc.k * tc.n)
		for _, rows := range []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 19, 20, 27, 28, 32, 34, 36, 124} {
			if rows%4 != 0 && !archsimd.X86.AVX512() {
				continue
			}
			padded := (rows + 3) / 4 * 4
			x := values(padded * tc.k)
			got, want := make([]float32, rows*tc.n), make([]float32, padded*tc.n)
			tc.fallback(x, w, nil, want)
			tc.run(x[:rows*tc.k:rows*tc.k], w, nil, got)
			if !slices.Equal(got, want[:len(got)]) {
				t.Errorf("%s: %d rows differ from AVX2", tc.name, rows)
			}
		}
	}
}
`), 0600); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command("go", "test", file, test)
	cmd.Env = append(os.Environ(), "GOAMD64=v3", "GOEXPERIMENT=simd", "CGO_ENABLED=0", "GOFLAGS=")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
}

func TestPartialSumProjectionDispatch(t *testing.T) {
	if bytes.Contains(kernels(384, 32, 8, true, true), []byte("AVX512")) {
		t.Fatal("partial sums require the original projection kernels")
	}
}

func TestSearchPermute(t *testing.T) {
	for _, tc := range []struct {
		width, lanes          int
		search, partial, want bool
	}{
		{384, 8, true, false, true},
		{384, 8, true, true, false},
		{384, 8, false, false, false},
		{384, 16, true, false, false},
		{768, 8, true, false, false},
	} {
		source := kernels(tc.width, 32, tc.lanes, tc.search, tc.partial)
		if tc.want && (bytes.Contains(source, []byte("AVX512Tail")) || bytes.Count(source, []byte("src3.Permute(")) != 4) {
			t.Fatal("expected four-row tiles for all four projections")
		}
		if bytes.Contains(source, []byte(".Permute(")) != tc.want {
			t.Errorf("unexpected projection for %+v", tc)
		}
	}
}
