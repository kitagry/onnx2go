package compiler

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/gogo/protobuf/proto"
)

func TestGenerate(t *testing.T) {
	m := example()
	g := m.Graph
	g.Inputs[0].Type.Tensor.Shape.Dims[1] = &Dim{Size: new(int64(2))}
	g.Weights = []*Tensor{{Name: "w", Dims: []int64{2, 1}, Kind: 1, Floats: []float32{2, 3}}}
	g.Nodes = []*Node{node("MatMul", "dot", "x", "w"), node("Relu", "z", "dot")}
	g.Outputs[0].Type.Tensor.Shape.Dims[1] = &Dim{Size: new(int64(1))}
	raw, e := proto.Marshal(m)
	if e != nil {
		t.Fatal(e)
	}
	dir := filepath.Join(t.TempDir(), "model")
	if e = Generate(raw, dir); e != nil {
		t.Fatal(e)
	}
	if e = Generate(raw, dir); e == nil {
		t.Fatal("overwrote existing output")
	}
	const test = `package model
import "testing"
func TestRun(t *testing.T){
 m,e:=Load("weights.bin");if e!=nil{t.Fatal(e)}
 v,e:=m.Run(map[string]Tensor{"x":{Rows:2,Cols:2,Data:[]float32{-1,0,3,4}}})
 if e!=nil||v["z"].Data[0]!=0||v["z"].Data[1]!=18{t.Fatal(v,e)}
}`
	if e = os.WriteFile(filepath.Join(dir, "run_test.go"), []byte(test), 0600); e != nil {
		t.Fatal(e)
	}
	c := exec.Command("go", "test", ".")
	c.Dir = dir
	c.Env = append(os.Environ(), "GOWORK=off", "GOPROXY=off")
	if out, e := c.CombinedOutput(); e != nil {
		t.Fatalf("%s: %v", out, e)
	}
}
