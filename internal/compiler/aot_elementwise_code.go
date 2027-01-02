package compiler

import (
	"fmt"
	"go/ast"
	"go/format"
	"go/parser"
	"go/token"
	"strings"
)

type elementKernel struct{ scalar, vector string }

func (a *aotGenerator) elementKernel(p elementPlan, nodes []*Node) elementKernel {
	var scalar, vector strings.Builder
	args := []string{"ws *workspace"}
	vars := map[string]string{}
	var shape, load strings.Builder
	for i, name := range p.tensors {
		x := fmt.Sprintf("x%d", i)
		args = append(args, x+" Tensor")
		if i > 0 {
			fmt.Fprintf(&shape, "if !sameElementShape(x0,%s){return Tensor{},false}\n", x)
		}
		vars[name] = x + "v"
	}
	for i, name := range p.scalars {
		s := fmt.Sprintf("s%d", i)
		args = append(args, s+" float32")
		vars[name] = s
	}
	inverse := map[string]bool{}
	for _, n := range nodes[p.start : p.end+1] {
		if n.Op == "Div" && a.normalized[n.Out[0]] {
			s := vars[n.In[1]]
			if !inverse[s] {
				inverse[s] = true
				fmt.Fprintf(&load, "%sinv:=float32(1/%s)\n", s, s)
			}
		}
	}
	fmt.Fprintf(&scalar, "(%s)(Tensor,bool){\n%s%s y:=allocate[float32](x0.Shape,ws)\ni:=0\n", strings.Join(args, ","), shape.String(), load.String())
	head := scalar.String()
	scalar.Reset()
	vector.WriteString(head)
	vector.WriteString("mask:=archsimd.BroadcastUint32x16(0x7f800000)\nfor ;i+16<=len(y.Data);i+=16{\n")
	scalar.WriteString("for ;i<len(y.Data);i++{\n")
	for i := range p.tensors {
		fmt.Fprintf(&scalar, "x%dv:=x%d.Data[i]\n", i, i)
		fmt.Fprintf(&vector, "x%dv:=archsimd.LoadFloat32x16(x%d.Data[i:])\n", i, i)
	}
	step := 0
	for j := p.start; j <= p.end; j++ {
		n := nodes[j]
		if n.Op == "Constant" {
			continue
		}
		x := vars[n.In[0]]
		v := fmt.Sprintf("t%d", step)
		var expr, vec string
		switch n.Op {
		case "Erf":
			emitElementErf(&scalar, v, x, false)
			emitElementErf(&vector, v, x, true)
		case "Neg":
			expr = "-" + x
			vec = x + ".Neg()"
		default:
			y := vars[n.In[1]]
			op := n.Op
			if op == "Div" && a.normalized[n.Out[0]] {
				op = "Mul"
				y += "inv"
			}
			sym := map[string]string{"Add": "+", "Sub": "-", "Mul": "*", "Div": "/"}[op]
			expr = "float32(" + x + sym + y + ")"
			vec = elementVector(x) + "." + op + "(" + elementVector(y) + ")"
		}
		if n.Op != "Erf" {
			fmt.Fprintf(&scalar, "%s:=%s\n", v, expr)
			fmt.Fprintf(&vector, "%s:=%s\n", v, vec)
		}
		if j == p.end {
			fmt.Fprintf(&scalar, "y.Data[i]=%s\n", v)
			fmt.Fprintf(&vector, "if bad.ToBits()!=0 {ws.release(y);return Tensor{},false}\n%s.Store(y.Data[i:])\n}\n", v)
		} else {
			fmt.Fprintf(&scalar, "if math.Float32bits(%s)&0x7f800000==0x7f800000{ws.release(y);return Tensor{},false}\n", v)
			bits := v + ".AsUint32x16().And(mask).Equal(mask)"
			if step == 0 {
				fmt.Fprintf(&vector, "bad:=%s\n", bits)
			} else {
				fmt.Fprintf(&vector, "bad=bad.Or(%s)\n", bits)
			}
		}
		vars[n.Out[0]] = v
		step++
	}
	scalar.WriteString("}\nif finite(y)!=nil{ws.release(y);return Tensor{},false}\nreturn y,true\n}\n")
	tail := scalar.String()
	vector.WriteString(tail)
	return elementKernel{head + tail, vector.String()}
}

func elementVector(x string) string {
	if strings.HasPrefix(x, "s") {
		return "archsimd.BroadcastFloat32x16(" + x + ")"
	}
	return x
}

func (a *aotGenerator) elementFiles(files map[string][]byte, pkg string) error {
	if len(a.kernels) == 0 {
		return nil
	}
	for _, simd := range []bool{false, true} {
		var b strings.Builder
		tag, file := "!goexperiment.simd || !amd64.v4", "elementwise_default.go"
		if simd {
			tag, file = "goexperiment.simd && amd64.v4", "elementwise_amd64.go"
		}
		fmt.Fprintf(&b, "//go:build %s\n\npackage %s\nimport \"math\"\n", tag, pkg)
		if simd {
			b.WriteString("import \"simd/archsimd\"\n")
		}
		b.WriteString("import \"slices\"\nfunc sameElementShape(x,y Tensor)bool{return slices.Equal(x.Shape,y.Shape)}\n")
		for i, k := range a.kernels {
			body := k.scalar
			if simd {
				body = k.vector
			}
			fmt.Fprintf(&b, "func elementwise%d%s", i, body)
		}
		src, err := format.Source([]byte(b.String()))
		if err != nil {
			return err
		}
		files[file] = src
	}
	return nil
}

func emitElementErf(b *strings.Builder, out, in string, vector bool) {
	file, typ := "erf", "float32"
	if vector {
		file, typ = "erf_amd64", "archsimd.Float32x16"
	}
	path := "_aot/" + file + ".go"
	src, err := aotFiles.ReadFile(path)
	check(err == nil, "invalid Erf source %s: %v", path, err)
	set := token.NewFileSet()
	f, err := parser.ParseFile(set, path, src, 0)
	check(err == nil, "invalid Erf source %s: %v", path, err)
	var loop *ast.ForStmt
	ast.Inspect(f, func(n ast.Node) bool {
		if x, ok := n.(*ast.ForStmt); ok {
			check(loop == nil, "ambiguous Erf loop in %s", path)
			loop = x
			return false
		}
		return true
	})
	check(loop != nil && len(loop.Body.List) > 2, "missing Erf loop in %s", path)
	check(bindErfLoop(loop.Body.List, out, in, vector), "invalid Erf boundaries in %s", path)
	fmt.Fprintf(b, "var %s %s\n", out, typ)
	if vector {
		fmt.Fprintln(b, "{v:=archsimd.BroadcastFloat32x16")
	}
	if err := format.Node(b, set, loop.Body); err != nil {
		panic(err)
	}
	if vector {
		b.WriteString("}")
	}
	b.WriteByte('\n')
}

func bindErfLoop(stmts []ast.Stmt, out, in string, vector bool) bool {
	if len(stmts) < 3 {
		return false
	}
	load, ok := stmts[0].(*ast.AssignStmt)
	if !ok || len(load.Rhs) != 1 {
		return false
	}
	input := "z := x.Data[i]"
	if vector {
		input = "z := archsimd.LoadFloat32x16(x[i:])"
	}
	if astString(load) != input {
		return false
	}
	last := len(stmts) - 1
	var rhs ast.Expr
	if vector {
		expr, ok := stmts[last].(*ast.ExprStmt)
		if !ok {
			return false
		}
		call, ok := expr.X.(*ast.CallExpr)
		if !ok || len(call.Args) != 1 || call.Ellipsis.IsValid() {
			return false
		}
		store, ok := call.Fun.(*ast.SelectorExpr)
		if !ok || store.Sel.Name != "Store" || astString(call.Args[0]) != "y[i:]" {
			return false
		}
		rhs = store.X
	} else {
		store, ok := stmts[last].(*ast.AssignStmt)
		if !ok || store.Tok != token.ASSIGN || len(store.Lhs) != 1 || len(store.Rhs) != 1 || astString(store.Lhs[0]) != "y.Data[i]" {
			return false
		}
		rhs = store.Rhs[0]
	}
	load.Rhs[0] = ast.NewIdent(in)
	stmts[last] = &ast.AssignStmt{Lhs: []ast.Expr{ast.NewIdent(out)}, Tok: token.ASSIGN, Rhs: []ast.Expr{rhs}}
	return true
}

func astString(n ast.Node) string {
	var b strings.Builder
	if format.Node(&b, token.NewFileSet(), n) != nil {
		return ""
	}
	return b.String()
}
