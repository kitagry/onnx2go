package compiler

import (
	"fmt"
	"go/ast"
	"go/format"
	"go/parser"
	"go/token"
	"strings"
)

type elementKernel struct{ scalar, vector, neon string }

func (a *aotGenerator) elementKernel(p elementPlan, nodes []*Node) elementKernel {
	var scalar, vector, neon, constants strings.Builder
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
	neon.WriteString("for ;i+4<=len(y.Data);i+=4{\n")
	for i := range p.tensors {
		fmt.Fprintf(&neon, "x%dv:=archsimd.LoadFloat32x4(x%d.Data[i:])\n", i, i)
	}
	repeated := map[string]bool{}
	repeat := func(x string) string {
		if !strings.HasPrefix(x, "s") {
			return x
		}
		if !repeated[x] {
			repeated[x] = true
			fmt.Fprintf(&constants, "%sv:=archsimd.BroadcastFloat32x4(%s)\n", x, x)
		}
		return x + "v"
	}
	step := 0
	for j := p.start; j <= p.end; j++ {
		n := nodes[j]
		if n.Op == "Constant" {
			continue
		}
		x := vars[n.In[0]]
		v := fmt.Sprintf("t%d", step)
		var expr, vec, lanes string
		switch n.Op {
		case "Erf":
			emitElementErf(&scalar, v, x, 0)
			emitElementErf(&vector, v, x, 16)
			setup := emitElementErf(&neon, v, x, 4)
			if !repeated["erf"] {
				repeated["erf"] = true
				constants.WriteString(setup)
			}
		case "Neg":
			expr = "-" + x
			vec = x + ".Neg()"
			lanes = vec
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
			lanes = repeat(x) + "." + op + "(" + repeat(y) + ")"
		}
		if n.Op != "Erf" {
			fmt.Fprintf(&scalar, "%s:=%s\n", v, expr)
			fmt.Fprintf(&vector, "%s:=%s\n", v, vec)
			fmt.Fprintf(&neon, "%s:=%s\n", v, lanes)
		}
		if j == p.end {
			fmt.Fprintf(&scalar, "y.Data[i]=%s\n", v)
			fmt.Fprintf(&vector, "if bad.ToBits()!=0 {ws.release(y);return Tensor{},false}\n%s.Store(y.Data[i:])\n}\n", v)
			fmt.Fprintf(&neon, "%s.Store(y.Data[i:])\n}\nif bad.ToInt32x4().ReduceMin()!=0 {ws.release(y);return Tensor{},false}\n", v)
		} else {
			fmt.Fprintf(&scalar, "if math.Float32bits(%s)&0x7f800000==0x7f800000{ws.release(y);return Tensor{},false}\n", v)
			bits := v + ".AsUint32x16().And(mask).Equal(mask)"
			if step == 0 {
				fmt.Fprintf(&vector, "bad:=%s\n", bits)
			} else {
				fmt.Fprintf(&vector, "bad=bad.Or(%s)\n", bits)
			}
			fmt.Fprintf(&neon, "bad=bad.Or(%s.ToBits().And(mask).Equal(mask))\n", v)
		}
		vars[n.Out[0]] = v
		step++
	}
	scalar.WriteString("}\nif finite(y)!=nil{ws.release(y);return Tensor{},false}\nreturn y,true\n}\n")
	tail := scalar.String()
	vector.WriteString(tail)
	setup := head + "var bad archsimd.Mask32x4\nmask:=archsimd.BroadcastUint32x4(0x7f800000)\n" + constants.String()
	return elementKernel{head + tail, vector.String(), setup + neon.String() + tail}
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
	for _, v := range []struct {
		tag, file string
		body      func(elementKernel) string
	}{
		{"!goexperiment.simd || (!amd64.v4 && !arm64)", "elementwise_default.go", func(k elementKernel) string { return k.scalar }},
		{"goexperiment.simd && amd64.v4", "elementwise_amd64.go", func(k elementKernel) string { return k.vector }},
		{"goexperiment.simd && arm64", "elementwise_arm64.go", func(k elementKernel) string { return k.neon }},
	} {
		var b strings.Builder
		fmt.Fprintf(&b, "//go:build %s\n\npackage %s\nimport \"math\"\n", v.tag, pkg)
		if v.file != "elementwise_default.go" {
			b.WriteString("import \"simd/archsimd\"\n")
		}
		b.WriteString("import \"slices\"\nfunc sameElementShape(x,y Tensor)bool{return slices.Equal(x.Shape,y.Shape)}\n")
		for i, k := range a.kernels {
			fmt.Fprintf(&b, "func elementwise%d%s", i, v.body(k))
		}
		src, err := format.Source([]byte(b.String()))
		if err != nil {
			return err
		}
		files[v.file] = src
	}
	return nil
}

// emitElementErf inlines the Erf loop body. It returns the declarations that precede the loop.
func emitElementErf(b *strings.Builder, out, in string, lanes int) string {
	file, typ := "erf", "float32"
	if lanes > 0 {
		file, typ = map[int]string{4: "erf_arm64", 16: "erf_amd64"}[lanes], fmt.Sprintf("archsimd.Float32x%d", lanes)
	}
	path := "_aot/" + file + ".go"
	src, err := aotFiles.ReadFile(path)
	check(err == nil, "invalid Erf source %s: %v", path, err)
	set := token.NewFileSet()
	f, err := parser.ParseFile(set, path, src, 0)
	check(err == nil, "invalid Erf source %s: %v", path, err)
	var loop *ast.ForStmt
	var setup strings.Builder
	ast.Inspect(f, func(n ast.Node) bool {
		if x, ok := n.(*ast.ForStmt); ok {
			check(loop == nil, "ambiguous Erf loop in %s", path)
			loop = x
			return false
		}
		return true
	})
	check(loop != nil && len(loop.Body.List) > 2, "missing Erf loop in %s", path)
	for _, d := range f.Decls {
		fn, ok := d.(*ast.FuncDecl)
		if !ok {
			continue
		}
		for _, s := range fn.Body.List {
			if s == loop {
				break
			}
			if text := astString(s); text != "i := 0" {
				setup.WriteString(text + "\n")
			}
		}
	}
	check(bindErfLoop(loop.Body.List, out, in, lanes), "invalid Erf boundaries in %s", path)
	fmt.Fprintf(b, "var %s %s\n", out, typ)
	if lanes == 16 {
		fmt.Fprintln(b, "{v:=archsimd.BroadcastFloat32x16")
	}
	if err := format.Node(b, set, loop.Body); err != nil {
		panic(err)
	}
	if lanes == 16 {
		b.WriteString("}")
	}
	b.WriteByte('\n')
	return setup.String()
}

func bindErfLoop(stmts []ast.Stmt, out, in string, lanes int) bool {
	if len(stmts) < 3 {
		return false
	}
	load, ok := stmts[0].(*ast.AssignStmt)
	if !ok || len(load.Rhs) != 1 {
		return false
	}
	input := "z := x.Data[i]"
	if lanes > 0 {
		input = fmt.Sprintf("z := archsimd.LoadFloat32x%d(x[i:])", lanes)
	}
	if astString(load) != input {
		return false
	}
	last := len(stmts) - 1
	var rhs ast.Expr
	if lanes > 0 {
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
