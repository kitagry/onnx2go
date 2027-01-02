from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h


ROOT = Path(__file__).resolve().parents[1]


class TestAOTOpSet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.cli = Path(tmp.name) / "onnx2go"
        subprocess.run(["go", "build", "-o", cls.cli, "./cmd/onnx2go"],
                       cwd=ROOT, check=True)

    def generate(self, imports, supported, graph=None, run=None):
        if graph is None:
            x = h.make_tensor_value_info("x", 1, ["n", 2])
            y = h.make_tensor_value_info("y", 1, ["n", 2])
            w = h.make_tensor("w", 1, [2, 2], [1, 0, 0, 1])
            graph = h.make_graph([h.make_node("MatMul", ["x", "w"], ["y"])],
                                 "product", [x], [y], [w])
        model = h.make_model(graph, opset_imports=imports, ir_version=9)
        if supported:
            onnx.checker.check_model(model)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "go.mod").write_text("module example.org/client\n\ngo 1.27.0\n")
            onnx.save(model, root / "input.onnx")
            result = subprocess.run([self.cli, "generate", "input.onnx", "--aot",
                                     "--output", "net"], cwd=root,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode == 0, supported, result.stderr)
            self.assertEqual((root / "net").exists(), supported)
            if run:
                run(root, model)

    def test_matmul(self):
        for version in (11, 14, 17, 18):
            with self.subTest(version=version):
                self.generate([h.make_opsetid("", version)], True)

    def test_unsupported_imports(self):
        default = h.make_opsetid("", 18)
        other = h.make_opsetid("custom", 11)
        for imports in ([], [other], [default, other], [default, default],
                        [h.make_opsetid("", 12)], [h.make_opsetid("", 19)]):
            with self.subTest(imports=imports):
                self.generate(imports, False)

    def test_encoder_ops(self):
        for version in (11, 14, 17, 18):
            with self.subTest(version=version):
                x = h.make_tensor_value_info("x", 1, ["n", 3])
                y = h.make_tensor_value_info("y", 1, ["n", 3])
                weights = [h.make_tensor("p", 1, [3], [1, 2, 3])]
                if version >= 13:
                    weights.append(h.make_tensor("axes", 7, [1], [-1]))
                axes = ["axes"] if version >= 13 else []
                attr = {} if axes else {"axes": [-1]}
                nodes = [
                    h.make_node("Pow", ["x", "p"], ["power"]),
                    h.make_node("ReduceMean", ["power"] + (axes if version == 18 else []),
                                ["mean"], keepdims=0, **({} if version == 18 else {"axes": [-1]})),
                    h.make_node("Unsqueeze", ["mean"] + axes, ["col"], **attr),
                    h.make_node("Mul", ["power", "col"], ["shift"]),
                    h.make_node("Softmax", ["shift"], ["y"]),
                ]
                graph = h.make_graph(nodes, "encoder", [x], [y], weights)
                self.generate([h.make_opsetid("", version)], True, graph, self.compare)

    def compare(self, root, model):
        (root / "main.go").write_text('''package main
import ("context"; "encoding/binary"; "os"; "example.org/client/net")
func main(){
 p,err:=net.Load("net/weights.bin"); if err!=nil{panic(err)}
 for _,n:=range []int{1,513}{
  x:=net.Tensor{Shape:[]int{n,3},Data:make([]float32,n*3)}
  for i:=range x.Data{x.Data[i]=float32(i%17-8)/8}
  y,err:=p.Run(context.Background(),net.Input{X:x});if err!=nil{panic(err)}
  if err:=binary.Write(os.Stdout,binary.LittleEndian,y.Y.Data);err!=nil{panic(err)}
 }
}
''')
        session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
        expected = []
        for n in (1, 513):
            x = ((np.arange(n * 3) % 17 - 8) / 8).astype(np.float32).reshape(n, 3)
            expected.append(session.run(None, {"x": x})[0].ravel())
        output = subprocess.check_output(["go", "run", "."], cwd=root)
        np.testing.assert_allclose(np.frombuffer(output, "<f4"), np.concatenate(expected),
                                   rtol=1e-4, atol=1e-5, equal_nan=False)

    def test_invalid_versions(self):
        x = h.make_tensor_value_info("x", 1, [2, 3, 4])
        y = h.make_tensor_value_info("y", 1, [2, 3, 4])
        axes = h.make_tensor("a", 7, [1], [-1])
        for version, op, inputs, attrs in (
            (11, "Softmax", ["x"], {}),
            (11, "Softmax", ["x"], {"axis": -2}),
            (11, "Unsqueeze", ["x", "a"], {}),
            (11, "Squeeze", ["x", "a"], {}),
            (11, "Split", ["x", "a"], {}),
            (11, "LessOrEqual", ["x", "x"], {}),
            (11, "Reshape", ["x", "a"], {"allowzero": 0}),
            (14, "LayerNormalization", ["x", "x"], {}),
            (14, "Shape", ["x"], {"start": 0}),
            (14, "Unsqueeze", ["x"], {"axes": [0]}),
            (14, "ReduceMean", ["x", "a"], {}),
            (14, "ReduceMean", ["x"], {"noop_with_empty_axes": 1}),
            (17, "ReduceMean", ["x", "a"], {}),
            (17, "ReduceMean", ["x"], {"noop_with_empty_axes": 1}),
            (17, "LayerNormalization", ["x", "x"], {"axis": 1}),
            (17, "LayerNormalization", ["x", "x"], {"stash_type": 10}),
            (17, "Split", ["x"], {"num_outputs": 1}),
            (17, "Split", ["x"], {}),
            (18, "ReduceMean", ["x"], {"axes": [-1]}),
            (18, "ReduceMean", ["x"], {"keepdims": 2}),
            (18, "Pow", ["x", "a"], {}),
        ):
            with self.subTest(version=version, op=op, attrs=attrs):
                graph = h.make_graph([h.make_node(op, inputs, ["y"], **attrs)],
                                     "invalid", [x], [y], [axes] if "a" in inputs else [])
                self.generate([h.make_opsetid("", version)], False, graph)

    def test_split_normalization(self):
        x = h.make_tensor_value_info("x", 1, ["n", 3])
        y = h.make_tensor_value_info("y", 1, ["n", 3])
        weights = [h.make_tensor("sizes", 7, [2], [1, 2]),
                   h.make_tensor("scale", 1, [3], [1, 2, 3])]
        nodes = [h.make_node("Split", ["x", "sizes"], ["a", "b"], axis=-1),
                 h.make_node("Concat", ["b", "a"], ["u"], axis=1),
                 h.make_node("LayerNormalization", ["u", "scale"], ["y"])]
        graph = h.make_graph(nodes, "split_norm", [x], [y], weights)
        for version in (17, 18):
            with self.subTest(version=version):
                self.generate([h.make_opsetid("", version)], True, graph, self.compare)

    def test_axes(self):
        x = h.make_tensor_value_info("x", 1, ["n", 3])
        y = h.make_tensor_value_info("y", 1, ["n", 3])
        for version in (11, 14, 17, 18):
            with self.subTest(version=version):
                inputs = ["x", ""] if version == 18 else ["x"]
                nodes = [h.make_node("ReduceMean", inputs, ["avg"]),
                         h.make_node("Sub", ["x", "avg"], ["centered"])]
                if version == 18:
                    nodes.append(h.make_node("ReduceMean", ["centered"], ["y"],
                                             noop_with_empty_axes=1, keepdims=0))
                else:
                    nodes[-1].output[0] = "y"
                graph = h.make_graph(nodes, "axes", [x], [y])
                self.generate([h.make_opsetid("", version)], True, graph, self.compare)
        for dims in ([0], [1, 0]):
            axes = h.make_tensor("axes", 7, dims, [])
            node = h.make_node("ReduceMean", ["x", "axes"], ["y"], noop_with_empty_axes=1)
            graph = h.make_graph([node], "empty", [x], [y], [axes])
            self.generate([h.make_opsetid("", 18)], False, graph)

    def test_runtime_axes(self):
        def check(root, model):
            (root / "net/axes_test.go").write_text('''package net
import ("testing"; "slices"; "context")
func TestAxes(t *testing.T) {
 p,err:=Load("weights.bin")
 if err!=nil{t.Fatal(err)}
 in:=Tensor{Shape:[]int{512,3},Data:make([]float32,1536)}
 for i:=range in.Data{in.Data[i]=float32(i)}
 out,err:=p.Run(context.Background(),Input{X:in})
 if err!=nil{t.Fatal(err)}
 for i,v:=range out.Y.Data{if v!=float32(3*i+1){t.Fatal(i,v)}}

 x:=Tensor{Shape:[]int{512,2},Data:make([]float32,1024)}
 for i:=range x.Data{x.Data[i]=float32(i)}
 for _,a:=range []IntTensor{
  {},{Shape:[]int{1,0}},{Shape:[]int{1}},{Shape:[]int{2},Data:[]int64{-1}},
  {Shape:[]int{1},Data:[]int64{-3}},{Shape:[]int{1},Data:[]int64{2}},
  {Shape:[]int{1},Data:[]int64{0}},
 }{
  func(){
   defer func(){if _,ok:=recover().(invalid);!ok{t.Fatal(a)}}()
   reduceMean(x,a,true,true)
  }()
 }
 var ws workspace
 empty:=IntTensor{Shape:[]int{0}}
 y:=reduceMean(x,empty,false,true,&ws)
 if !slices.Equal(x.Data,y.Data)||!slices.Equal(x.Shape,y.Shape){t.Fatal("identity")}
 y.Data[0]=42
 if x.Data[0]!=0{t.Fatal("alias")}
 ws.release(y)
 avg:=reduceMean(x,IntTensor{Shape:[]int{1},Data:[]int64{1}},true,false,&ws)
 if !slices.Equal(avg.Shape,[]int{512,1})||avg.Data[511]!=1022.5{t.Fatal("last axis")}
 reused:=reduceMean(x,empty,false,true,&ws)
 if &reused.Data[0]!=&y.Data[0]||reused.Data[0]!=0{t.Fatal("reuse")}
 z:=reduceMean(x,empty,false,false)
 if len(z.Shape)!=0||len(z.Data)!=1||z.Data[0]!=511.5{t.Fatal("all axes")}
}
''')
            subprocess.run(["go", "test", "./net"], cwd=root, check=True)

        x = h.make_tensor_value_info("x", 1, ["n", 3])
        y = h.make_tensor_value_info("y", 1, ["n", 1])
        nodes = [h.make_node("ReduceMean", ["x"], ["tmp"], axes=[-1]),
                 h.make_node("ReduceMean", ["tmp"], ["next"], axes=[-1]),
                 h.make_node("ReduceMean", ["next"], ["y"], axes=[-1])]
        self.generate([h.make_opsetid("", 14)], True, h.make_graph(nodes, "mean", [x], [y]), check)

    def test_legacy_softmax(self):
        x = h.make_tensor_value_info("x", 1, ["n", 3])
        y = h.make_tensor_value_info("y", 1, ["n", 3])
        for axis in (-1, 2, None):
            attrs = {} if axis is None else {"axis": axis}
            nodes = [h.make_node("Unsqueeze", ["x"], ["u"], axes=[1]),
                     h.make_node("Softmax", ["u"], ["p"], **attrs),
                     h.make_node("Squeeze", ["p"], ["y"], axes=[1])]
            graph = h.make_graph(nodes, "legacy", [x], [y])
            with self.subTest(axis=axis):
                self.generate([h.make_opsetid("", 11)], True, graph,
                              self.reject_dynamic_axis if axis is None else self.compare)

    def reject_dynamic_axis(self, root, model):
        (root / "main.go").write_text('''package main
import ("context"; "example.org/client/net")
func main(){
 p,err:=net.Load("net/weights.bin");if err!=nil{panic(err)}
 x:=net.Tensor{Shape:[]int{2,3},Data:make([]float32,6)}
 if _,err:=p.Run(context.Background(),net.Input{X:x});err==nil{panic("accepted non-final axis")}
}
''')
        subprocess.run(["go", "run", "."], cwd=root, check=True)

    def test_pow_after_erf(self):
        def check(root, model):
            code = (root / "net/model.go").read_text()
            self.assertIn(":= div(", code)
            self.assertNotIn(":= divForErf(", code)

        x = h.make_tensor_value_info("x", 1, [1])
        y = h.make_tensor_value_info("y", 1, [1])
        scale = h.make_tensor("scale", 1, [], [np.sqrt(2)])
        for args in (["delta", "x"], ["x", "delta"]):
            with self.subTest(args=args):
                nodes = [h.make_node("Div", ["x", "scale"], ["q"]),
                         h.make_node("Erf", ["q"], ["e"]),
                         h.make_node("Sub", ["e", "x"], ["delta"]),
                         h.make_node("Pow", args, ["y"])]
                graph = h.make_graph(nodes, "power", [x], [y], [scale])
                self.generate([h.make_opsetid("", 18)], True, graph, check)

    def test_static_reductions(self):
        x = h.make_tensor_value_info("x", 1, [2, 3])
        y = h.make_tensor_value_info("y", 1, [2, 1])
        for version, source in [(11, "attr"), (14, "attr"), (17, "attr"), (18, "init"), (18, "node")]:
            for axes in ([1], [-1], [0], [-2], [2], [-3], [0, 1]):
                with self.subTest(version=version, source=source, axes=axes):
                    nodes, weights, inputs, attrs = [], [], ["x"], {}
                    if source == "attr":
                        attrs["axes"] = axes
                    else:
                        inputs.append("a")
                        t = onnx.numpy_helper.from_array(np.array(axes, np.int64), "a")
                        if source == "init":
                            weights.append(t)
                        else:
                            nodes.append(h.make_node("Constant", [], ["a"], value=t))
                    nodes.append(h.make_node("ReduceMean", inputs, ["y"], **attrs))
                    graph = h.make_graph(nodes, "reduce", [x], [y], weights)
                    self.generate([h.make_opsetid("", version)], axes in ([1], [-1]), graph)

    def test_dynamic_reduction(self):
        def run(root, model):
            (root / "main.go").write_text('''package main
import ("context"; "example.org/client/net")
func main(){
 p,err:=net.Load("net/weights.bin");if err!=nil{panic(err)}
 x:=net.Tensor{Shape:[]int{2,3},Data:[]float32{1,2,3,4,5,6}}
 for _,axis:=range []int64{0,-2,1,-1,2,-3}{
  a:=net.IntTensor{Shape:[]int{1},Data:[]int64{axis}}
  y,err:=p.Run(context.Background(),net.Input{X:x,A:a})
  if axis==1||axis == -1{
   if err!=nil||y.Y.Data[0]!=2||y.Y.Data[1]!=5{panic("last axis")}
  }else if err==nil{panic("unsupported axis")}
 }
}
''')
            subprocess.run(["go", "run", "."], cwd=root, check=True)

        x = h.make_tensor_value_info("x", 1, [2, 3])
        a = h.make_tensor_value_info("a", 7, [1])
        y = h.make_tensor_value_info("y", 1, ["m", "n"])
        nodes = [h.make_node("Transpose", ["x"], ["u"], perm=[0, 1]),
                 h.make_node("ReduceMean", ["u", "a"], ["y"])]
        graph = h.make_graph(nodes, "dynamic", [x, a], [y])
        self.generate([h.make_opsetid("", 18)], True, graph, run)

    def test_chained_reductions(self):
        x = h.make_tensor_value_info("x", 1, [2, 3])
        for version in (11, 14, 17, 18):
            cases = [(-1, 1, 0, 0, None), (-1, 1, 0, 1, [2, 1]),
                     (-1, 0, 0, 1, None), (-1, 0, 0, 0, [1]),
                     (None, 0, 0, -1, None), (None, 1, 0, 1, [1, 1])]
            if version == 18:
                cases.extend([(None, 0, 1, 0, None), (None, 0, 1, 1, [2, 1]),
                              ("dynamic", 0, 0, 1, None), ("dynamic", 0, 0, 0, [1])])
            for axis, keep, noop, second, result in cases:
                with self.subTest(version=version, first=axis, keep=keep, noop=noop, second=second):
                    nodes, weights, inputs = [], [], [x]
                    for src, dst, d, k in [("x", "u", axis, keep), ("u", "y", second, 1)]:
                        args, attrs = [src], {"keepdims": k}
                        if d is not None:
                            if version == 18:
                                name = src + "_axis"
                                args.append(name)
                                if d == "dynamic":
                                    inputs.append(h.make_tensor_value_info(name, 7, [1]))
                                else:
                                    weights.append(h.make_tensor(name, 7, [1], [d]))
                            else:
                                attrs["axes"] = [d]
                        elif noop:
                            attrs["noop_with_empty_axes"] = 1
                        nodes.append(h.make_node("ReduceMean", args, [dst], **attrs))
                    y = h.make_tensor_value_info("y", 1, result if result is not None else [1])
                    graph = h.make_graph(nodes, "chain", inputs, [y], weights)
                    self.generate([h.make_opsetid("", version)], result is not None, graph)
