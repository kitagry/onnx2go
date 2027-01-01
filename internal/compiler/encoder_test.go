//go:build amd64.v3 || arm64

package compiler

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func TestGeneratedEncoder(t *testing.T) {
	const width = 256
	weights := map[string]*Tensor{}
	for name, shape := range map[string][2]int{
		"embed": {3, width}, "scale": {1, width}, "square": {width, width},
		"in": {width, 8 * width}, "out": {4 * width, width}, "freq": {1, 32},
		"class": {1, width}, "bias": {1, 1},
	} {
		data := make([]float32, shape[0]*shape[1])
		for i := range data {
			data[i] = float32((i*17+i/width)%31-15) / 256
			if name == "scale" {
				data[i] = 1
			}
		}
		weights[name] = &Tensor{Kind: 1, Dims: []int64{int64(shape[0]), int64(shape[1])}, Floats: data}
	}
	square := []string{"square"}
	p := &Plan{Constants: weights, Outputs: []string{"logits"}, Encoder: &Encoder{
		Fields: []string{"embed", "scale", "scale", "square", "scale", "class", "bias"},
		Layers: []Layer{{
			QKV: [3][]string{square, square, square}, Proj: square, Scale: []string{"scale"},
			In: []string{"in"}, Out: []string{"out"}, Frequency: "freq", Local: true,
		}},
	}}
	dir := filepath.Join(t.TempDir(), "model")
	if err := generatePlan(p, dir, "model", "model", true); err != nil {
		t.Fatal(err)
	}
	src, err := os.ReadFile("testdata/encoder_test.go")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "encoder_test.go"), src, 0600); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command("go", "test", "-buildvcs=false", "-v")
	if os.Getenv("BENCH_ENCODER") == "1" {
		cmd.Args = append(cmd.Args, "-bench=Encoder", "-count=3", "-benchmem")
	} else {
		cmd.Args = append(cmd.Args, "-count=1")
	}
	cmd.Args = append(cmd.Args, ".", "./cmd/rerank")
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), "GOEXPERIMENT=simd", "CGO_ENABLED=0", "GOWORK=off", "GOPROXY=off", "GOFLAGS=")
	out, err := cmd.CombinedOutput()
	t.Logf("%s", out)
	if err != nil {
		t.Fatal(err)
	}
}
