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
	runGenerated(t, m, `package model
import "testing"
func TestRun(t *testing.T){
 m,e:=Load("weights.bin");if e!=nil{t.Fatal(e)}
 v,e:=m.RunMap(map[string]Tensor{"x":{Rows:2,Cols:2,Data:[]float32{-1,0,3,4}}})
 if e!=nil||v["z"].Data[0]!=0||v["z"].Data[1]!=18{t.Fatal(v,e)}
}`)
}

func TestTypedRun(t *testing.T) {
	m := example()
	g := m.Graph
	a, b := value("a-b", "B", "N"), value("a_b", "B", "N")
	for _, v := range []*Value{a, b} {
		v.Type.Tensor.Shape.Dims = []*Dim{{Size: new(int64(1))}, {Size: new(int64(1))}}
	}
	g.Inputs = []*Value{a, b}
	g.Weights = []*Tensor{{Name: "a_b", Kind: 1, Dims: []int64{1, 1}, Floats: []float32{3}}}
	g.Nodes = []*Node{node("Add", "1.out", "a-b", "a_b")}
	g.Outputs = []*Value{{Name: "1.out", Type: a.Type}, a}
	runGenerated(t, m, `package model
import("testing";"context")
func TestTyped(t *testing.T){
 m,e:=Load("weights.bin");if e!=nil{t.Fatal(e)}
 if _,e=m.Run(t.Context(),Input{});e==nil{t.Fatal("missing required input")}
 in:=Input{AB:Tensor{1,1,[]float32{2}}}
 v,e:=m.Run(t.Context(),in);if e!=nil||v.Value1Out.Data[0]!=5||v.AB.Data[0]!=2{t.Fatal(v,e)}
 in.AB2=&Tensor{1,1,[]float32{7}}
 v,e=m.Run(t.Context(),in);if e!=nil||v.Value1Out.Data[0]!=9{t.Fatal(v,e)}
 in.AB2.Rows=2
 if _,e=m.Run(t.Context(),in);e==nil{t.Fatal("invalid shape")}
 ctx,cancel:=context.WithCancel(t.Context());cancel()
 if _,e=m.Run(ctx,in);e!=context.Canceled{t.Fatal(e)}
}`)
}

func runGenerated(t *testing.T, m *Model, test string) {
	t.Helper()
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

func TestOutputDirectory(t *testing.T) {
	raw, err := proto.Marshal(example())
	if err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(t.TempDir(), "nested", "model")
	if err = Generate(raw, dir+string(os.PathSeparator)); err != nil {
		t.Fatal(err)
	}
	if _, err = os.Stat(filepath.Join(dir, "go.mod")); err != nil {
		t.Fatal(err)
	}
}

func TestFailedWrite(t *testing.T) {
	parent := t.TempDir()
	dir := filepath.Join(parent, "model")
	if err := publish(dir, map[string][]byte{"go.mod": nil, "invalid\x00name": nil}); err == nil {
		t.Fatal("invalid path accepted")
	}
	if entries, err := os.ReadDir(parent); err != nil || len(entries) > 0 {
		t.Fatal(entries, err)
	}
	if err := publish(dir, map[string][]byte{"go.mod": nil}); err != nil {
		t.Fatal(err)
	}
}

func TestOptionalElement(t *testing.T) {
	m := example()
	m.Sets[0].Version = 15
	g := m.Graph
	g.Inputs[0].Type = &Type{Optional: &OptionalType{Elem: g.Inputs[0].Type}}
	if _, err := Analyze(m); err == nil {
		t.Fatal("optional used as a tensor")
	}
	g.Nodes = []*Node{node("OptionalGetElement", "z", "x")}
	runGenerated(t, m, `package model
import "testing"
func TestOptional(t *testing.T){
 m,e:=Load("weights.bin");if e!=nil{t.Fatal(e)}
 if _,e=m.Run(t.Context(),Input{});e==nil{t.Fatal("unwrapped absent value")}
 out,e:=m.Run(t.Context(),Input{X:&Tensor{1,1,[]float32{-3}}})
 if e!=nil||out.Z.Data[0]!=-3{t.Fatal(out,e)}
}`)
}

func TestUnusedOptional(t *testing.T) {
	m := example()
	m.Sets[0].Version = 15
	g := m.Graph
	g.Inputs = append(g.Inputs, &Value{Name: "unused", Type: &Type{Optional: &OptionalType{Elem: g.Inputs[0].Type}}})
	runGenerated(t, m, `package model
import "testing"
func TestAbsent(t *testing.T){
 m,e:=Load("weights.bin");if e!=nil{t.Fatal(e)}
 out,e:=m.Run(t.Context(),Input{X:Tensor{1,1,[]float32{2}}})
 if e!=nil||out.Z.Data[0]!=6{t.Fatal(out,e)}
}`)
}

func TestDynamicDefault(t *testing.T) {
	m := example()
	g := m.Graph
	g.Inputs[0].Type.Tensor.Shape.Dims[1] = &Dim{Size: new(int64(2))}
	g.Outputs[0].Type = g.Inputs[0].Type
	w := &Tensor{Name: "x", Kind: 1, Dims: []int64{2, 1}, Floats: []float32{1, 2}}
	g.Weights = []*Tensor{w}
	if _, err := Analyze(m); err == nil {
		t.Fatal("invalid fixed dimension")
	}
	w.Dims = []int64{1, 2}
	runGenerated(t, m, `package model
import "testing"
func TestDefault(t *testing.T){
 m,e:=Load("weights.bin");if e!=nil{t.Fatal(e)}
 out,e:=m.Run(t.Context(),Input{})
 if e!=nil||out.Z.Rows!=1||out.Z.Data[1]!=6{t.Fatal(out,e)}
 out,e=m.Run(t.Context(),Input{X:&Tensor{2,2,[]float32{1,2,3,4}}})
 if e!=nil||out.Z.Rows!=2||out.Z.Data[3]!=20{t.Fatal(out,e)}
}`)
}
