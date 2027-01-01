import os
import re
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import onnx
from onnx import helper as h
import onnxruntime as ort


ROOT = Path(__file__).resolve().parents[1]


def graph(branch):
    nodes = [h.make_node("MatMul", ["x", "w"], ["m"])]
    if branch:
        nodes += [h.make_node("Relu", ["m"], ["r"]),
                  h.make_node("Add", ["r", "m"], ["y"])]
    else:
        nodes += [h.make_node("Add", ["m", "b"], ["a"]),
                  h.make_node("Relu", ["a"], ["y"])]
    weights = [h.make_tensor("w", 1, [2, 2], [1, -2, 3, 4])]
    if not branch:
        weights.append(h.make_tensor("b", 1, [2], [-1, 2]))
    x, y = [h.make_tensor_value_info(k, 1, ["batch", 2]) for k in ("x", "y")]
    return h.make_model(h.make_graph(nodes, "test", [x], [y], weights),
                        opset_imports=[h.make_opsetid("", 18)], ir_version=9)


def declaration_count(code, name):
    pattern = rf"^[ \t]*func[ \t]+{re.escape(name)}[ \t]*[\[(]"
    return len(re.findall(pattern, code, re.MULTILINE))


class TestAOT(unittest.TestCase):
    def test_declaration_count(self):
        for line, count in (
            ("func mul(x, y int) int { return x * y }", 1),
            ("func mul[T ~int](x, y T) T { return x * y }", 1),
            ("func multiplyRow() {}", 0),
            ("func mul_amd64[T any]() {}", 0),
            ("func mul2() {}", 0),
            ("// func mul() {}", 0),
        ):
            with self.subTest(line=line):
                self.assertEqual(declaration_count(line, "mul"), count)

    def test_connections(self):
        for branch in (False, True):
            with self.subTest(branch=branch), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                model = graph(branch)
                onnx.checker.check_model(model)
                onnx.save(model, root / "test.onnx")
                mod = "module example.org/client\n\ngo 1.27.0\n"
                (root / "go.mod").write_text(mod)
                result = subprocess.run(["go", "run", "./cmd/onnx2go", "generate",
                                         root / "test.onnx", "--aot", "--output", root / "net"],
                                        cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                code = "\n".join(p.read_text() for p in (root / "net").rglob("*.go"))
                self.assertGreater(code.rindex("ctx.Err()"), code.rindex(":= add("))
                self.assertGreater(code.rindex("ctx.Err()"), code.rindex(":= relu("))
                for op in ("matMul", "add", "relu"):
                    self.assertEqual(declaration_count(code, op), 1)
                    self.assertEqual(code.count(":= " + op + "("), 1)
                for op in ("mul", "flatProduct", "softmax"):
                    self.assertEqual(declaration_count(code, op), 0)
                for unused in ("onnx2go/runtime", "Step{"):
                    self.assertNotIn(unused, code)
                (root / "main.go").write_text('''package main
import ("context"; "math"; "example.org/client/net"; "encoding/binary"; "os")
func main(){
    p,err:=net.Load("net/weights.bin"); if err!=nil{panic(err)}
    for _,f:=range []float32{float32(math.NaN()),math.MaxFloat32}{
        x:=net.Tensor{Shape:[]int{1,2},Data:[]float32{f,f}}
        if _,err:=p.Run(context.Background(),net.Input{X:x});err==nil{panic("nonfinite")}
    }
    for _,b:=range []int{1,3}{
        x:=net.Tensor{Shape:[]int{b,2},Data:[]float32{-3,1,2,-1,0,2}[:2*b]}
        y,err:=p.Run(context.Background(),net.Input{X:x})
        if err!=nil{panic(err)}
        if len(y.Y.Shape)!=2 || y.Y.Shape[0]!=b || y.Y.Shape[1]!=2{panic("shape")}
        if err:=binary.Write(os.Stdout,binary.LittleEndian,y.Y.Data);err!=nil{panic(err)}
        x.Shape[1]=3
        if _,err:=p.Run(context.Background(),net.Input{X:x});err==nil{panic("bad shape")}
    }
}''')
                env = dict(os.environ, GOWORK="off", GOPROXY="off", CGO_ENABLED="0", GOFLAGS="-mod=readonly -buildvcs=false")
                deps = subprocess.check_output(["go", "list", "-deps", "."], cwd=root, env=env)
                self.assertNotIn(b"onnx2go", deps)
                subprocess.run(["go", "build", "-o", "client", "."], cwd=root, env=env, check=True)
                got = subprocess.check_output([root / "client"], cwd=root)
                self.assertEqual((root / "go.mod").read_text(), mod)
                self.assertFalse((root / "go.sum").exists())
                session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
                x = np.array([[-3, 1], [2, -1], [0, 2]], np.float32)
                expected = [session.run(None, {"x": x[:b]})[0] for b in (1, 3)]
                np.testing.assert_array_equal(np.frombuffer(got, "<f4"), np.concatenate(expected).ravel())

    def test_invalid(self):
        for cause in ("unsupported", "missing", "duplicate", "shape", "axis", "broadcast", "unreachable", "dimension", "flags"):
            with self.subTest(cause=cause), tempfile.TemporaryDirectory() as tmp:
                model = graph(False)
                nodes = model.graph.node
                flags = ["--aot"]
                if cause == "unsupported":
                    nodes[-1].op_type = "Tan"
                elif cause == "missing":
                    nodes[0].input[0] = "unknown"
                elif cause == "duplicate":
                    nodes[0].output[0] = "x"
                elif cause == "shape":
                    model.graph.input[0].type.tensor_type.shape.dim[1].dim_value = 3
                elif cause == "axis":
                    nodes[-1].CopyFrom(h.make_node("Softmax", ["a"], ["y"], axis=0))
                elif cause == "broadcast":
                    model.graph.initializer[1].CopyFrom(h.make_tensor("b", 1, [3], [1, 2, 3]))
                elif cause == "unreachable":
                    nodes.append(h.make_node("Add", ["x", "x"], ["unused"]))
                elif cause == "dimension":
                    for value in (model.graph.input[0], model.graph.output[0]):
                        value.type.tensor_type.shape.dim[0].dim_value = 2**63 - 1
                else:
                    flags.append("--bert")
                path = Path(tmp) / "test.onnx"
                onnx.save(model, path)
                out = Path(tmp) / "net"
                result = subprocess.run(["go", "run", "./cmd/onnx2go", "generate", path,
                                         "--output", out, *flags], cwd=ROOT, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(cause if cause != "flags" else "--bert and --aot", result.stderr)
                self.assertFalse(out.exists())

    def test_only_relu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = graph(False)
            model.graph.ClearField("initializer")
            model.graph.ClearField("node")
            model.graph.node.append(h.make_node("Relu", ["x"], ["y"]))
            onnx.save(model, root / "test.onnx")
            subprocess.run(["go", "run", "./cmd/onnx2go", "generate", root / "test.onnx",
                            "--output", root / "net", "--aot"], cwd=ROOT, check=True)
            code = "\n".join(p.read_text() for p in (root / "net").rglob("*.go"))
            self.assertEqual(declaration_count(code, "relu"), 1)
            self.assertNotIn("func (w *workspace) release(", code)
            self.assertEqual(declaration_count(code, "matMul"), 0)
            self.assertEqual(declaration_count(code, "add"), 0)
            subprocess.run(["go", "build", "."], cwd=root / "net", check=True,
                           env=dict(os.environ, GOWORK="off", GOPROXY="off", GOFLAGS="-buildvcs=false"))

    def test_large_product(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            x = h.make_tensor_value_info("x", 1, ["M", "K"])
            w = h.make_tensor_value_info("w", 1, [1, "N"])
            y = h.make_tensor_value_info("y", 1, ["M", "N"])
            nodes = [h.make_node("MatMul", ["x", "w"], ["y"])]
            model = h.make_model(h.make_graph(nodes, "outer", [x, w], [y]),
                                 opset_imports=[h.make_opsetid("", 18)], ir_version=9)
            onnx.save(model, root / "test.onnx")
            subprocess.run(["go", "run", "./cmd/onnx2go", "generate", root / "test.onnx",
                            "--aot", "--output", root / "net"], cwd=ROOT, check=True)
            (root / "net" / "outer_test.go").write_text('''package net
import ("testing";"context")
func TestOverflow(t *testing.T){
 const n=1<<24
 data:=make([]float32,n)
 _,err:=(Program{}).Run(context.Background(),Input{X:Tensor{[]int{n,1},data},W:Tensor{[]int{1,n},data}})
 if err==nil{t.Fatal("accepted oversized product")}
}''')
            subprocess.run(["go", "test", "."], cwd=root / "net", check=True,
                           env=dict(os.environ, GOWORK="off", GOPROXY="off", GOFLAGS="-buildvcs=false"))
