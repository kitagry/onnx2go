package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/gogo/protobuf/proto"
	c "onnx2go/internal/compiler"
)

func TestGenerate(t *testing.T) {
	t.Chdir(t.TempDir())
	write := func(name string, data []byte) {
		t.Helper()
		if err := os.WriteFile(name, data, 0600); err != nil {
			t.Fatal(err)
		}
	}
	write("go.mod", []byte("module example.org/app\n\ngo 1.27.0\n"))
	typ := &c.Type{Tensor: &c.TensorType{Kind: 1, Shape: &c.Shape{Dims: []*c.Dim{{Symbol: "B"}, {Symbol: "N"}}}}}
	raw, err := proto.Marshal(&c.Model{Sets: []*c.Set{{Version: 13}}, Graph: &c.Graph{
		Inputs: []*c.Value{{Name: "x", Type: typ}}, Outputs: []*c.Value{{Name: "z", Type: typ}},
		Nodes: []*c.Node{{Op: "Relu", In: []string{"x"}, Out: []string{"z"}}},
	}})
	if err != nil {
		t.Fatal(err)
	}
	write("m.onnx", raw)
	generate := func(args ...string) error { return run(append([]string{"generate", "m.onnx"}, args...)) }
	for _, dir := range []string{"my-model", "type", "_", "main", "documentation", "12x", ""} {
		if err := generate("--output", dir); err == nil || !strings.Contains(err.Error(), "--package") {
			t.Errorf("%q: %v", dir, err)
		}
		if _, err := os.Stat(dir); !os.IsNotExist(err) {
			t.Errorf("created %q", dir)
		}
	}
	for _, name := range []string{"", "func", "main", "documentation", "a-b", "_"} {
		if err := generate("--output", "valid", "--package", name); err == nil || !strings.Contains(err.Error(), "--package") {
			t.Errorf("%q: %v", name, err)
		}
	}
	if err := generate("--output", "internal/vendor/search"); err == nil || !strings.Contains(err.Error(), "vendor") {
		t.Errorf("vendor: %v", err)
	}
	for _, args := range [][]string{{"--output", "./internal/search/"}, {"--output", "internal/my-model", "--package", "mymodel"}, {"--package=custom", "--output", "other"}} {
		if err := generate(args...); err != nil {
			t.Error(err)
		}
	}
	write("app_test.go", []byte(`package app
import("testing";"example.org/app/internal/search";"example.org/app/internal/my-model";"example.org/app/other")
var _ mymodel.Tensor
var _ custom.Tensor
func TestImport(t *testing.T){
 m,e:=search.Load("internal/search/weights.bin");if e!=nil{t.Fatal(e)}
 v,e:=m.Run(t.Context(),search.Input{X:search.Tensor{Rows:1,Cols:2,Data:[]float32{-1,3}}})
 if e!=nil||v.Z.Data[1]!=3{t.Fatal(v,e)}
}`))
	cmd := exec.Command("go", "test", ".")
	cmd.Env = append(os.Environ(), "GOWORK=off", "GOPROXY=off")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("%s: %v", out, err)
	}
}

func TestEncoderImport(t *testing.T) {
	path := os.Getenv("MODEL")
	if path == "" {
		t.Skip("set MODEL")
	}
	path, err := filepath.Abs(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Chdir(t.TempDir())
	if err := os.WriteFile("go.mod", []byte("module example.org/app\n\ngo 1.27.0\n"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := run([]string{"generate", path, "--output", "./internal/search"}); err != nil {
		t.Fatal(err)
	}
	const src = `package app
import("example.org/app/internal/search";"testing")
func TestModel(t *testing.T){
 m,err:=search.Load("internal/search/out/model.bin");if err!=nil{t.Fatal(err)}
 in:=search.Input{
 InputIds:search.Tensor[int64]{Shape:[]int{1,2},Data:[]int64{1,2}},
 AttentionMask:search.Tensor[int64]{Shape:[]int{1,2},Data:[]int64{1,1}},
 }
 for range 2{
 t.Run("shared",func(t *testing.T){
 t.Parallel()
 out,err:=m.Run(t.Context(),in);if err!=nil||len(out.Logits.Data)!=1{t.Fatal(out,err)}
 })
 }
}`
	if err := os.WriteFile("app_test.go", []byte(src), 0600); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command("go", "test", "-buildvcs=false", ".", "./internal/search/cmd/rerank")
	cmd.Env = append(os.Environ(), "GOWORK=off", "GOPROXY=off", "GOEXPERIMENT=simd", "GOAMD64=v3", "CGO_ENABLED=0")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("%s: %v", out, err)
	}
}
