import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import onnx
from onnx import helper as h
import onnxruntime as ort


ROOT = Path(__file__).resolve().parents[1]


def value(name, dims, kind=1):
    return h.make_tensor_value_info(name, kind, dims)


def norm(x, y, **attrs):
    return h.make_node("BatchNormalization", [x, "scale", "bias", "mean", "var"], [y], **attrs)


def params():
    return [h.make_tensor(name, 1, [3], data) for name, data in (
        ("scale", [0.5, 2, -1]), ("bias", [1, 0.5, 2]),
        ("mean", [1, 2, 3]), ("var", [0.125, 0.5, 3]))]


class TestMNIST(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.cli = Path(tmp.name) / "onnx2go"
        subprocess.run(["go", "build", "-o", cls.cli, "./cmd/onnx2go"], cwd=ROOT, check=True)

    def generate(self, graph, version=17, reject=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "go.mod").write_text("module example.org/probe\n\ngo 1.27.0\n")
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", version)], ir_version=9)
        if not reject:
            onnx.checker.check_model(model)
        onnx.save(model, root / "input.onnx")
        result = subprocess.run([self.cli, "generate", "input.onnx", "--aot", "--output", "model"],
                                cwd=root, capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, not reject, result.stderr)
        self.assertEqual((root / "model").exists(), not reject)
        return root, model

    def compare(self, root, model, inputs, error=None):
        (root / "main.go").write_bytes((ROOT / "compat/main.go.txt").read_bytes())
        data = json.dumps([dict(Shape=x.shape, Data=x.flatten().tolist()) for x in inputs])
        result = subprocess.run(["go", "run", ".", "model/weights.bin"], cwd=root,
                                input=data, capture_output=True, text=True)
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
        feed = {i.name: x for i, x in zip(session.get_inputs(), inputs, strict=True)}
        for actual, expected in zip(json.loads(result.stdout), session.run(None, feed), strict=True):
            self.assertEqual(tuple(actual["Shape"]), expected.shape)
            if expected.dtype == np.int64:
                np.testing.assert_array_equal(actual["Data"], expected.flatten())
                continue
            np.testing.assert_allclose(actual["Data"], expected.flatten(), atol=1e-5,
                                       rtol=1e-4, equal_nan=False)

    def test_versions(self):
        for version in (11, 14, 17, 18):
            with self.subTest(version=version):
                attrs = {} if version == 11 else {"training_mode": 0}
                axis = {} if version in (11, 17) else {"axis": 1}
                nodes = [h.make_node("Flatten", ["x"], ["flat"], **axis),
                         norm("flat", "y", epsilon=0.25, momentum=0.75, **attrs)]
                graph = h.make_graph(nodes, "inference", [value("x", ["m", 1, "k", 1])],
                                     [value("y", ["m", 3])], params())
                root, model = self.generate(graph, version)
                self.compare(root, model, [np.arange(6, dtype=np.float32).reshape(2, 1, 3, 1)])
                if version == 17:
                    self.compare(root, model, [np.ones((2, 1, 4, 1), dtype=np.float32)], "BatchNormalization")

    def test_reject(self):
        for shape, attrs in (([], {}), ([2, 3], {"axis": 0}), ([2, 3], {"axis": -1}),
                             ([1, 1 << 29, 3], {}), (["m", "d", 1 << 29, 3], {})):
            node = h.make_node("Flatten", ["x"], ["y"], **attrs)
            graph = h.make_graph([node], "invalid", [value("x", shape)], [value("y", ["m", "n"])])
            self.generate(graph, reject=True)
        for version, attrs in ((11, {"training_mode": 0}), (14, {"training_mode": 1}),
                               (17, {"training_mode": 2}), (18, {"epsilon": -1.0}),
                               (17, {"momentum": 1}), (18, {"epsilon": 1})):
            graph = h.make_graph([norm("x", "y", **attrs)], "invalid", [value("x", [1, 3])],
                                 [value("y", [1, 3])], params())
            self.generate(graph, version, reject=True)
        for dims in ([1, 3, 1], [3], [1, 2]):
            graph = h.make_graph([norm("x", "y")], "invalid", [value("x", dims)],
                                 [value("y", dims)], params())
            self.generate(graph, reject=True)
        for index in range(4):
            for dims in ([1, 3], [2]):
                weights = params()
                weights[index] = h.make_tensor(weights[index].name, 1, dims, [1] * int(np.prod(dims)))
                graph = h.make_graph([norm("x", "y")], "invalid", [value("x", ["m", "c"])],
                                     [value("y", ["m", "c"])], weights)
                self.generate(graph, reject=True)
        for version in (11, 14, 17, 18):
            node = norm("x", "y")
            node.output.extend(["mean_out", "var_out"])
            graph = h.make_graph([node], "invalid", [value("x", [1, 3])],
                                 [value("y", [1, 3])], params())
            self.generate(graph, version, reject=True)

    def test_lifetime(self):
        weights = params() + [h.make_tensor("shape", 7, [2], [256, 3])]
        nodes = [norm("x", "first"),
                 h.make_node("Flatten", ["first"], ["flat"]),
                 h.make_node("Reshape", ["flat", "shape"], ["held"]),
                 norm("first", "second"), norm("second", "third"),
                 norm("third", "fourth"), norm("fourth", "last")]
        graph = h.make_graph(nodes, "lifetime", [value("x", [256, 3])],
                             [value(name, [256, 3]) for name in ("held", "last")], weights)
        root, model = self.generate(graph)
        code = (root / "model/model.go").read_text()
        self.assertRegex(code, r"batchNormalization\(.*?, &ws\)")
        self.assertNotIn("ws.release(v0)", code)
        self.compare(root, model, [np.arange(768, dtype=np.float32).reshape(256, 3) / 128])
        (root / "model/reuse_test.go").write_text("""package model
import ("testing"; "slices")
func TestReuse(t *testing.T){
 var ws workspace
 old:=allocate[float32]([]int{256,3})
 for i:=range old.Data{old.Data[i]=99}
 ws.release(old)
 x:=Tensor{Shape:[]int{256,3},Data:make([]float32,768)}
 v:=Tensor{Shape:[]int{3},Data:[]float32{1,2,3}}
 y:=batchNormalization(x,v,v,xVector(),v,0.25,&ws)
 if !slices.Equal(y.Shape,x.Shape)||&y.Data[0]!=&old.Data[0]{t.Fatal("buffer not reused")}
 for i,a:=range y.Data{if a!=v.Data[i%3]{t.Fatal(i,a)}}
}
func xVector()Tensor{return Tensor{Shape:[]int{3},Data:[]float32{0,0,0}}}
func TestOverflow(t *testing.T){
 defer func(){if _,ok:=recover().(invalid);!ok{t.Fatal("missing size check")}}()
 flatten(Tensor{Shape:[]int{1,1<<29,3}})
}
""")
        subprocess.run(["go", "test", "./model"], cwd=root, check=True)

    def test_rounding(self):
        weights = [h.make_tensor(name, 1, [1], [x])
                   for name, x in zip(("scale", "bias", "mean", "var"), (1, 0, 0, 1))]
        nodes = [norm("x", "z", epsilon=1e-7), h.make_node("Cast", ["z"], ["y"], to=7)]
        graph = h.make_graph(nodes, "rounding", [value("x", [1, 1])], [value("y", [1, 1], 7)], weights)
        root, model = self.generate(graph)
        self.compare(root, model, [np.ones((1, 1), dtype=np.float32)])

    def test_variance(self):
        for source in ("initializer", "constant", "input"):
            with self.subTest(source=source):
                weights = params()[:3]
                inputs = [value("x", [1, 3])]
                nodes = []
                var = h.make_tensor("var", 1, [3], [0, 1, -0.125])
                if source == "initializer":
                    weights.append(var)
                elif source == "constant":
                    nodes.append(h.make_node("Constant", [], ["var"], value=var))
                else:
                    inputs.append(value("var", [3]))
                nodes.append(norm("x", "y", epsilon=0.25))
                graph = h.make_graph(nodes, "variance", inputs, [value("y", [1, 3])], weights)
                root, model = self.generate(graph, reject=source != "input")
                if source == "input":
                    x = np.ones((1, 3), dtype=np.float32)
                    self.compare(root, model, [x, np.array([0, 1, -0.125], dtype=np.float32)],
                                 "negative variance")
                    self.compare(root, model, [x, np.array([0, 1, 0], dtype=np.float32)])

    def test_variance_after_erf(self):
        weights = params()[:3] + [h.make_tensor("d", 1, [], [np.sqrt(2)])]
        inputs = [value("x", [1, 3])] + [value(k, [3]) for k in ("a", "b", "other")]
        nodes = []
        for name in ("a", "b", "other"):
            nodes.extend([h.make_node("Div", [name, "d"], [name + "_q"]),
                          h.make_node("Erf", [name + "_q"], [name + "_e"])])
        nodes.extend([h.make_node("Sub", ["a_e", "b_e"], ["var"]),
                      norm("x", "y"),
                      h.make_node("Add", ["other_e", "bias"], ["control"])])
        outputs = [value("y", [1, 3]), value("b_q", [3]), value("control", [3])]
        graph = h.make_graph(nodes, "variance", inputs, outputs, weights)
        root, model = self.generate(graph)
        code = (root / "model/model.go").read_text()
        a = np.array([0.03, 0.3, 0.1], dtype=np.float32)
        with self.subTest("rounding"):
            self.compare(root, model, [np.ones((1, 3), dtype=np.float32), a, a.copy(), a.copy()])
        with self.subTest("selection"):
            self.assertIn("divForErf(in.Other,", code)
            self.assertNotIn("divForErf(in.A,", code)
            self.assertNotIn("divForErf(in.B,", code)
