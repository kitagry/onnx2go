package compiler

import (
	"go/ast"
	"go/parser"
	"go/token"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
	"testing"

	"github.com/gogo/protobuf/proto"
)

func elementModel(nodes ...*Node) *Graph {
	return &Graph{Inputs: []*Value{value("x", "B", "D")}, Outputs: []*Value{value("y", "B", "D")}, Weights: []*Tensor{{Name: "c", Kind: 1, Floats: []float32{3}}}, Nodes: nodes}
}

func elementCode(t *testing.T, g *Graph, dir string, opt aotOptions) string {
	t.Helper()
	raw, err := proto.Marshal(&Model{Graph: g, Sets: []*Set{{Version: 18}}})
	if err != nil {
		t.Fatal(err)
	}
	if err = generateAOT(raw, dir, nil, opt); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(dir, "model.go"))
	if err != nil {
		t.Fatal(err)
	}
	return string(data)
}

func TestElementwiseSelection(t *testing.T) {
	for _, tc := range []struct {
		name  string
		ok    bool
		nodes []*Node
	}{
		{"read original", true, []*Node{node("Add", "a", "c", "x"), node("Mul", "y", "x", "a")}},
		{"constant divisor", true, []*Node{node("Neg", "a", "x"), node("Div", "y", "a", "c")}},
		{"sub", true, []*Node{node("Sub", "a", "c", "x"), node("Add", "y", "a", "x")}},
		{"dynamic divisor", false, []*Node{node("Neg", "a", "x"), node("Div", "y", "a", "x")}},
		{"twice", false, []*Node{node("Neg", "a", "x"), node("Mul", "y", "a", "a")}},
		{"branch", false, []*Node{node("Neg", "a", "x"), node("Add", "y", "a", "c"), node("Relu", "z", "a")}},
		{"public", false, []*Node{node("Neg", "a", "x"), node("Add", "y", "a", "c")}},
		{"zero", false, []*Node{node("Neg", "a", "x"), node("Div", "y", "a", "c")}},
		{"view", false, []*Node{node("Flatten", "v", "x"), node("Neg", "a", "v"), node("Add", "y", "a", "c")}},
		{"index", false, []*Node{node("Neg", "a", "x"), node("Transpose", "b", "a"), node("Neg", "y", "b")}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g := elementModel(tc.nodes...)
			switch tc.name {
			case "branch":
				g.Outputs = append(g.Outputs, value("z", "B", "D"))
			case "public":
				g.Outputs = append(g.Outputs, value("a", "B", "D"))
			case "zero":
				g.Weights[0].Floats[0] = float32(math.Copysign(0, -1))
			}
			code := elementCode(t, g, filepath.Join(t.TempDir(), "net"), aotOptions{})
			want := 0
			if tc.ok {
				want = 1
			}
			if elementCalls(t, code) != want {
				t.Errorf("expected elementwise=%t", tc.ok)
			}
		})
	}
}

func TestElementwiseConstant(t *testing.T) {
	k := node("Constant", "d")
	k.Attr = []*Attribute{{Name: "value", Kind: 4, T: &Tensor{Kind: 1, Floats: []float32{0.5}}}}
	g := elementModel(node("Neg", "a", "x"), k, node("Mul", "y", "a", "d"), node("Add", "z", "x", "d"))
	g.Outputs = append(g.Outputs, value("z", "B", "D"))
	for _, disabled := range []bool{true, false} {
		s := elementCode(t, g, filepath.Join(t.TempDir(), "net"), aotOptions{disableElementwise: disabled})
		if (elementCalls(t, s) == 1) == disabled || !strings.Contains(s, "add(in.X, p.weights[1]") {
			t.Fatal("constant scope or option")
		}
	}
}

func elementCalls(t *testing.T, code string) int {
	t.Helper()
	f, err := parser.ParseFile(token.NewFileSet(), "model.go", code, 0)
	if err != nil {
		t.Fatal(err)
	}
	re := regexp.MustCompile("^elementwise[0-9]+$")
	count := 0
	for _, d := range f.Decls {
		fn, ok := d.(*ast.FuncDecl)
		if !ok || fn.Recv == nil || fn.Name.Name != "Run" {
			continue
		}
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			if c, ok := n.(*ast.CallExpr); ok {
				if id, ok := c.Fun.(*ast.Ident); ok && re.MatchString(id.Name) {
					count++
				}
			}
			return true
		})
		return count
	}
	t.Fatal("missing Run")
	return 0
}

func TestElementwiseRun(t *testing.T) {
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "go.mod"), []byte("module example.org/compare\n\ngo 1.27.0\n"), 0600); err != nil {
		t.Fatal(err)
	}
	g := elementModel(node("Neg", "rhs", "other"), node("Div", "d", "x", "c"), node("Erf", "e", "d"), node("Add", "a", "e", "one"), node("Mul", "m", "x", "a"), node("Mul", "half", "m", "scale"), node("Mul", "y", "half", "rhs"),
		node("Neg", "n", "x"), node("Sub", "s", "one", "n"), node("Div", "q", "s", "three"))
	g.Inputs = append(g.Inputs, value("other", "C", "W"))
	g.Outputs = []*Value{value("y", "Y", "Z"), value("q", "B", "D")}
	g.Weights[0].Floats[0] = math.Sqrt2
	for i, name := range []string{"one", "scale", "three"} {
		g.Weights = append(g.Weights, &Tensor{Name: name, Kind: 1, Floats: []float32{[]float32{1, .5, 3}[i]}})
	}
	for _, pkg := range []string{"on", "off"} {
		code := elementCode(t, g, filepath.Join(root, pkg), aotOptions{disableElementwise: pkg == "off"})
		want := 0
		if pkg == "on" {
			want = 2
		}
		if n := elementCalls(t, code); n != want || !strings.Contains(code, "divForErf(") || !strings.Contains(code, ":= div(") {
			t.Fatal(pkg, n)
		}
	}
	if err := os.WriteFile(filepath.Join(root, "compare_test.go"), []byte(elementComparison), 0600); err != nil {
		t.Fatal(err)
	}
	testElements(t, root)
}

func testElements(t *testing.T, dir string) {
	t.Helper()
	runs := [][]string{{"test", "GOEXPERIMENT="}, {"vet", "GOOS=linux", "GOARCH=arm64", "GOEXPERIMENT="}, {"vet", "GOOS=linux", "GOARCH=arm64", "GOEXPERIMENT=simd"},
		{"vet", "GOOS=linux", "GOARCH=amd64", "GOEXPERIMENT="}, {"vet", "GOOS=linux", "GOARCH=amd64", "GOAMD64=v3", "GOEXPERIMENT=simd"}, {"vet", "GOOS=linux", "GOARCH=amd64", "GOAMD64=v4", "GOEXPERIMENT=simd"}}
	if runtime.GOARCH == "arm64" {
		runs = append(runs, []string{"test", "GOEXPERIMENT=simd"})
	}
	for _, run := range runs {
		cmd := exec.CommandContext(t.Context(), "go", run[0], "./...")
		cmd.Dir = dir
		cmd.Env = append(append(os.Environ(), "GOWORK=off", "CGO_ENABLED=0", "GOFLAGS="), run[1:]...)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("%v: %v: %s", run, err, out)
		}
	}
}

const elementComparison = `package compare

import (
	"context"
	"fmt"
	"math"
	"slices"
	"testing"

	"example.org/compare/off"
	"example.org/compare/on"
)

func TestCompare(t *testing.T) {
	a, err := on.Load("on/weights.bin")
	if err != nil {
		t.Fatal(err)
	}
	b, err := off.Load("off/weights.bin")
	if err != nil {
		t.Fatal(err)
	}
	eq := func(a, b []float32) bool {
		return slices.EqualFunc(a, b, func(x, y float32) bool { return math.Float32bits(x) == math.Float32bits(y) })
	}
	for _, n := range []int{1, 15, 16, 17, 31, 32, 33, 529} {
		for _, k := range []int{n, 1, n + 1} {
			x := make([]float32, n)
			v := []float32{0, math.Float32frombits(1 << 31), math.SmallestNonzeroFloat32, -math.SmallestNonzeroFloat32, -1, 1, 0.1, 1.5, 3, -4, 6}
			for i := range x {
				x[i] = v[i%len(v)]
			}
			y := slices.Repeat([]float32{-1}, k)
			for _, ctx := range []context.Context{context.Background(), t.Context()} {
				for _, bad := range []bool{false, true} {
					if bad {
						x[n-1] = math.MaxFloat32
					}
					old := slices.Clone(x)
					z, e := a.Run(ctx, on.Input{X: on.Tensor{Shape: []int{1, n}, Data: x}, Other: on.Tensor{Shape: []int{1, k}, Data: y}})
					w, f := b.Run(ctx, off.Input{X: off.Tensor{Shape: []int{1, n}, Data: x}, Other: off.Tensor{Shape: []int{1, k}, Data: y}})
					if !eq(x, old) || fmt.Sprint(e) != fmt.Sprint(f) || !eq(z.Y.Data, w.Y.Data) || !eq(z.Q.Data, w.Q.Data) || !slices.Equal(z.Y.Shape, w.Y.Shape) {
						t.Fatal(n, k, e, f)
					}
					if bad || n != 1 && k != 1 && k != n {
						if e == nil {
							t.Fatal("expected error")
						}
					} else if e != nil {
						t.Fatal(e)
					}
					x[n-1] = v[(n-1)%len(v)]
				}
			}
		}
	}
}
`

func TestElementwiseInputAlias(t *testing.T) {
	g := elementModel(node("Add", "a", "x", "other"), node("Mul", "y", "a", "c"))
	g.Inputs = append(g.Inputs, value("other", "B", "D"))
	if elementCalls(t, elementCode(t, g, filepath.Join(t.TempDir(), "net"), aotOptions{})) != 0 {
		t.Fatal("potentially aliased inputs")
	}
}

func TestElementwiseErf(t *testing.T) {
	g := elementModel(node("Erf", "a", "x"), node("Erf", "y", "a"))
	g.Weights = nil
	dir := filepath.Join(t.TempDir(), "net")
	if elementCalls(t, elementCode(t, g, dir, aotOptions{})) != 1 {
		t.Fatal("missing call")
	}
	for _, v := range []struct {
		file           string
		scalar, vector int
	}{{"default", 2, 0}, {"amd64", 2, 2}, {"arm64", 2, 2}} {
		b, err := os.ReadFile(filepath.Join(dir, "elementwise_"+v.file+".go"))
		if err != nil {
			t.Fatal(err)
		}
		code := string(b)
		if strings.Contains(code, "erfValue(") || strings.Contains(code, "erfVector(") || strings.Count(code, "exponential(") != v.scalar || strings.Count(code, ".LessEqual(") != v.vector {
			t.Errorf("expected inline expressions in %s", v.file)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "bits_test.go"), []byte(erfBits), 0600); err != nil {
		t.Fatal(err)
	}
	testElements(t, dir)
}

func TestErfLoopBoundary(t *testing.T) {
	for _, tc := range []struct {
		lanes    int
		old, new string
	}{
		{0, "z := x.Data[i]", "z := x.Data[i+1]"},
		{0, "z := x.Data[i]", "read()"},
		{0, "y.Data[i] = p", "y.Data[i-1] = p"},
		{0, "y.Data[i] = p", "write(p)"},
		{16, "LoadFloat32x16(x[i:])", "LoadFloat32x16(x[:])"},
		{16, "z := archsimd.LoadFloat32x16(x[i:])", "read()"},
		{16, ".Store(y[i:])", ".Store(y[:])"},
		{16, ".Store(y[i:])", ".Write(y[i:])"},
		{16, ".Store(y[i:])", ""},
		{4, "LoadFloat32x4(x[i:])", "LoadFloat32x4(x[:])"},
		{4, ".Store(y[i:])", ".Store(y[:])"},
	} {
		path := map[int]string{0: "_aot/erf.go", 4: "_aot/erf_arm64.go", 16: "_aot/erf_amd64.go"}[tc.lanes]
		src, err := aotFiles.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		for _, valid := range []bool{true, false} {
			s := string(src)
			if !valid {
				s = strings.Replace(s, tc.old, tc.new, 1)
				if s == string(src) {
					t.Fatal("fixture")
				}
			}
			f, err := parser.ParseFile(token.NewFileSet(), path, s, 0)
			if err != nil {
				t.Fatal(err)
			}
			var found bool
			ast.Inspect(f, func(n ast.Node) bool {
				if loop, ok := n.(*ast.ForStmt); ok {
					found = true
					if bindErfLoop(loop.Body.List, "out", "in", tc.lanes) != valid {
						t.Errorf("%s: %s", path, tc.new)
					}
				}
				return true
			})
			if !found {
				t.Fatal(path)
			}
		}
	}
}

const erfBits = `package net
import (
"context"
"math"
"math/rand/v2"
"testing"
)
// Inputs shorter than a vector take the scalar path.
func scalarErf(x float32)float32{return erf(Tensor{[]int{1},[]float32{x}}).Data[0]}
func TestBits(t *testing.T){
 p,e:=Load("weights.bin");if e!=nil{t.Fatal(e)}
 rng:=rand.New(rand.NewPCG(1,2))
 for n:=1;n<=47;n++{
 x:=allocate[float32]([]int{1,n})
 for i:=range x.Data{
 v:=[]float32{0,math.Float32frombits(1<<31),math.SmallestNonzeroFloat32,-math.SmallestNonzeroFloat32,.921875,math.Nextafter32(.921875,1),3.925,-3.925,math.MaxFloat32,-math.MaxFloat32}
 x.Data[i]=v[i%len(v)]
 if i%3==2{x.Data[i]=float32(rng.NormFloat64()*2)}
 }
 single:=erf(x)
 got,err:=p.Run(context.Background(),Input{X:x})
 if err!=nil{t.Fatal(err)}
 for i,v:=range got.Y.Data{
 one:=scalarErf(x.Data[i])
 if math.Float32bits(single.Data[i])!=math.Float32bits(one){t.Fatal("erf",n,i)}
 if math.Float32bits(v)!=math.Float32bits(scalarErf(one)){t.Fatal(n,i)}
 }
 }
}
`

func TestElementwiseOverflow(t *testing.T) {
	g := elementModel(node("Mul", "a", "x", "c"), node("Erf", "y", "a"))
	dir := filepath.Join(t.TempDir(), "net")
	if elementCalls(t, elementCode(t, g, dir, aotOptions{})) != 1 {
		t.Fatal("missing call")
	}
	if err := os.WriteFile(filepath.Join(dir, "overflow_test.go"), []byte(elementOverflow), 0600); err != nil {
		t.Fatal(err)
	}
	testElements(t, dir)
}

const elementOverflow = `package net
import (
"context"
"math"
"testing"
)
func TestOverflow(t *testing.T){
 p,e:=Load("weights.bin");if e!=nil{t.Fatal(e)}
 for _,n:=range []int{3,4,23}{
 for i:=range n{
 for _,v:=range []float32{math.MaxFloat32,-math.MaxFloat32}{
 x:=allocate[float32]([]int{1,n})
 if _,err:=p.Run(context.Background(),Input{X:x});err!=nil{t.Fatal(err)}
 x.Data[i]=v
 if _,err:=p.Run(context.Background(),Input{X:x});err==nil{t.Fatal("accepted overflow",n,i)}
 }
 }
 }
}
`

func TestElementwiseFinite(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "net")
	elementCode(t, elementModel(node("Mul", "y", "x", "c")), dir, aotOptions{})
	if err := os.WriteFile(filepath.Join(dir, "finite_test.go"), []byte(finiteCheck), 0600); err != nil {
		t.Fatal(err)
	}
	testElements(t, dir)
}

const finiteCheck = `package net
import (
"math"
"testing"
)
func TestFinite(t *testing.T){
 if err:=finite(tensor[int64]{[]int{1},[]int64{math.MaxInt64}});err!=nil{t.Fatal(err)}
 for n:=range 50{
 x:=Tensor{[]int{n},make([]float32,n)}
 good:=[]float32{math.MaxFloat32,-math.MaxFloat32,math.SmallestNonzeroFloat32,math.Float32frombits(1<<31)}
 for i:=range x.Data{x.Data[i]=good[i%len(good)]}
 if err:=finite(x);err!=nil{t.Fatal(n,err)}
 for i,old:=range x.Data{
 for _,bits:=range []uint32{0x7f800000,0xff800000,0x7f800001,0xff800001,0x7fc00000,0xffffffff}{
 x.Data[i]=math.Float32frombits(bits)
 if finite(x)==nil{t.Fatalf("accepted %x at %d of %d",bits,i,n)}
 }
 x.Data[i]=old
 }
 }
}
`
