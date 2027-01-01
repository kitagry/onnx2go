//go:build amd64.v3 || arm64

package compiler

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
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
	if err := os.CopyFS(dir, os.DirFS("testdata")); err != nil {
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

func TestPartialSums(t *testing.T) {
	var e emitter
	e.partialSums = true
	e.line(`package model
 import ("simd/archsimd";"testing")`)
	for _, k := range []int{384, 768, 1152, 1536} {
		name := fmt.Sprintf("project%d", k)
		e.tiled(name, k, 16, 4, true, 1)
		e.line(`func TestK%d(t *testing.T){
   const k=%d
   x,w,r,y:=make([]float32,k*4),make([]float32,k*16),make([]float32,64),make([]float32,64)
   for i:=range x{x[i]=1}
   for i:=range r{r[i]=3}
   for j:=range 16{
    w[j]=1<<26
    w[256*16+j]=-(1<<26)
    w[257*16+j]=1
    w[(k-1)*16+j]=16
   }
   %s(x,w,r,y)
   for _,a:=range y{if a!=19{t.Fatal(a)}}
  }`, k, k, name)
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "tile_test.go"), []byte(e.String()), 0600); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command("go", "test", "tile_test.go")
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), "GOEXPERIMENT=simd", "CGO_ENABLED=0", "GOWORK=off", "GOPROXY=off", "GOFLAGS=")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("%s: %v", out, err)
	}
}

func TestMLAS(t *testing.T) {
	if runtime.GOARCH != "amd64" {
		t.Skip("amd64")
	}
	dir := t.TempDir()
	files := map[string][]byte{"kernel.go": kernels(384, 32, 8, true, true), "test.go": []byte("package main\nconst headWidth=32")}
	src, err := sources.ReadFile("_runtime/mlas.go")
	if err != nil {
		t.Fatal(err)
	}
	files["mlas.go"] = src
	files["ops_test.go"] = []byte(`package main
 import("testing";"math")
 func TestSoftmax(t *testing.T){
 for _,n:=range []int{1,7,15,17,8191,8192}{
  x:=make([]float32,(n+lanes-1)/lanes*lanes)
  for i:=range n{x[i]=-math.MaxFloat32}
  softmax(x,n,-math.MaxFloat32)
  for _,v:=range x[:n]{if v!=1/float32(n){t.Fatal(n,v)}}
  for i:=range n{x[i]=0};x[n-1]=-math.MaxFloat32
  if n>1{softmax(x,n,0);if x[n-1]!=0||x[0]!=1/float32(n-1){t.Fatal(n,x[0])}}
 }
 }
 func TestActivation(t *testing.T){
 for _,n:=range []int{768,1152}{
 x:=make([]float32,n)
 for i:=range x{x[i]=float32(i%128-64)/12}
 activation(x)
 for i,v:=range x{
 a:=float64(float32(i%128-64)/12)
 if math.Abs(float64(v)-a*.5*(1+math.Erf(a/math.Sqrt2)))>1e-6{t.Fatal(i,v)}
 }
 }
 }`)
	var names []string
	for name, data := range files {
		if err := os.WriteFile(filepath.Join(dir, name), data, 0600); err != nil {
			t.Fatal(err)
		}
		names = append(names, name)
	}
	cmd := exec.Command("go", append([]string{"test"}, names...)...)
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), "GOAMD64=v3", "GOEXPERIMENT=simd", "CGO_ENABLED=0", "GOWORK=off", "GOPROXY=off", "GOFLAGS=")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("%s: %v", out, err)
	}
}
