//go:build amd64.v3 || arm64

package compiler

import (
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"testing"
)

func TestGeneratedActivation(t *testing.T) {
	lanes := 8
	if runtime.GOARCH == "arm64" {
		lanes = 4
	}
	dir := t.TempDir()
	src, err := sources.ReadFile("_runtime/standard.go")
	if err != nil {
		t.Fatal(err)
	}
	for name, data := range map[string][]byte{
		"standard.go": src,
		"kernel.go":   kernels(384, 32, lanes, true, false),
		"activation_test.go": []byte(`package main

import (
	"math"
	"testing"
)

const width, headWidth, epsilon = 384, 32, 1e-12

func TestActivation(t *testing.T) {
	check := func(input []float32) {
		x := append([]float32(nil), input...)
		activation(x)
		for i, v := range input {
			want := v * (1 + float32(math.Erf(float64(v/math.Sqrt2)))) * .5
			if math.Float32bits(x[i]) == math.Float32bits(want) || math.IsNaN(float64(x[i])) && math.IsNaN(float64(want)) {
				continue
			}
			if !(math.Abs(float64(x[i]-want)) <= 1e-6) {
				t.Fatalf("activation(%g) = %g, want %g", v, x[i], want)
			}
		}
	}
	x := make([]float32, 1<<20)
	for i := range x {
		x[i] = float32(i-len(x)/2) / 32768
	}
	check(x)
	for _, v := range []float32{0, math.SmallestNonzeroFloat32, math.Sqrt2, 4*math.Sqrt2, math.MaxFloat32, float32(math.Inf(1)), float32(math.NaN())} {
		for i := range 3*lanes {
			x[i] = []float32{v, math.Nextafter32(v, 0), math.Nextafter32(v, math.MaxFloat32)}[i%3]
			if i%2 != 0 {
				x[i] = -x[i]
			}
		}
		for n := 0; n <= 3*lanes; n++ {
			check(x[:n])
		}
	}
}
`),
	} {
		if err := os.WriteFile(filepath.Join(dir, name), data, 0600); err != nil {
			t.Fatal(err)
		}
	}
	cmd := exec.Command("go", "test", "standard.go", "kernel.go", "activation_test.go")
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), "GOEXPERIMENT=simd", "CGO_ENABLED=0", "GOWORK=off", "GOFLAGS=")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("%s: %v", out, err)
	}
}
