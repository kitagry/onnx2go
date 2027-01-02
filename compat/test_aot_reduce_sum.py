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


def value(name, shape, kind=7):
    return h.make_tensor_value_info(name, kind, shape)


class TestReduceSum(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.cli = Path(tmp.name) / "onnx2go"
        subprocess.run(["go", "build", "-o", cls.cli, "./cmd/onnx2go"], cwd=ROOT, check=True)

    def generate(self, inputs, nodes, shape, version=14, weights=(), reject=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "go.mod").write_text("module example.org/probe\n\ngo 1.27.0\n")
        graph = h.make_graph(nodes, "sum", inputs, [value("y", shape)], list(weights))
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", version)], ir_version=9)
        if not reject:
            onnx.checker.check_model(model)
        onnx.save(model, root / "input.onnx")
        result = subprocess.run([self.cli, "generate", "input.onnx", "--aot", "--output", "model"],
                                cwd=root, capture_output=True, text=True)
        if reject:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(reject, result.stderr)
            self.assertFalse((root / "model").exists())
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        (root / "main.go").write_bytes((ROOT / "compat/main.go.txt").read_bytes())
        return root

    def compare(self, root, *inputs, reject=None):
        arrays = [np.asarray(v, dtype=np.int64) for v in inputs]
        data = json.dumps([dict(Shape=v.shape, Data=v.flatten().tolist()) for v in arrays])
        result = subprocess.run(["go", "run", ".", "model/weights.bin"], cwd=root,
                                input=data, capture_output=True, text=True)
        if reject:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(reject, result.stderr)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        session = ort.InferenceSession(str(root / "input.onnx"), providers=["CPUExecutionProvider"])
        feed = {i.name: v for i, v in zip(session.get_inputs(), arrays, strict=True)}
        expected, = session.run(None, feed)
        actual, = json.loads(result.stdout)
        self.assertEqual(tuple(actual["Shape"]), expected.shape)
        self.assertEqual(actual["Data"], expected.flatten().tolist())

    def test_mask(self):
        axes = h.make_tensor("axes", 7, [1], [1])
        nodes = [h.make_node("Constant", [], ["axis"], value=axes),
                 h.make_node("ReduceSum", ["attention_mask", "axis"], ["y"], keepdims=0)]
        root = self.generate([value("attention_mask", ["b", "s"])], nodes, ["b"])
        self.compare(root, [[1, 0, 1], [0, 0, 0]])
        self.compare(root, [[1]])

    def test_versions(self):
        for version, attrs in [(14, {}), (17, {"keepdims": 1}), (18, {"noop_with_empty_axes": 0})]:
            axes = h.make_tensor("a", 7, [1], [-1])
            node = h.make_node("ReduceSum", ["x", "a"], ["y"], **attrs)
            root = self.generate([value("x", [2, "n"])], [node], [2, 1], version, [axes])
            self.compare(root, [[-5, 2, 4], [1, -1, -2]])

    def test_scalar(self):
        inputs = [value("x", ["n"]), value("a", ["k"])]
        node = h.make_node("ReduceSum", ["x", "a"], ["y"], keepdims=0)
        root = self.generate(inputs, [node], [])
        self.compare(root, [4, -5], [0])
        self.compare(root, [1], [-1])
        for axes in ([1], [-2], [0, 0]):
            self.compare(root, [1], axes, reject="ReduceSum")
        node.output[0] = "s"
        second = h.make_node("ReduceSum", ["s", "a"], ["y"])
        self.generate(inputs, [node, second], [], reject="scalar")

    def test_limits(self):
        node = h.make_node("ReduceSum", ["x", "a"], ["y"], keepdims=0)
        root = self.generate([value("x", [4, 2]), value("a", [1])], [node], [4])
        top = 2**63 - 1
        low = -top - 1
        self.compare(root, [[top, 0], [low, 0], [top - 1, 1], [low + 1, -1]], [-1])

    def test_overflow(self):
        node = h.make_node("ReduceSum", ["x", "a"], ["y"], keepdims=0)
        root = self.generate([value("x", [2, 3]), value("a", [1])], [node], [2])
        top = 2**63 - 1
        low = -top - 1
        for row in [[top, 1, 0], [low, -1, 0], [top, 1, -1], [low, -1, 1]]:
            with self.subTest(row=row):
                self.compare(root, [[1, 2, 3], row], [1], reject="ReduceSum overflow")
        self.compare(root, [[top, -1, 1], [low, 1, -1]], [1])

    def test_dynamic(self):
        nodes = [h.make_node("Cast", ["x"], ["data"], to=7),
                 h.make_node("Cast", ["a"], ["axes"], to=7),
                 h.make_node("ReduceSum", ["data", "axes"], ["y"])]
        for shape, axes in [([], [0]), ([2], [[0]]), ([2], 0), ([2, 1], [0])]:
            root = self.generate([value("x", shape), value("a", np.shape(axes))], nodes, [1])
            self.compare(root, np.ones(shape), axes, reject="ReduceSum")

    def test_rejection(self):
        x = value("x", [2, 3])
        a = value("a", [1])
        for version, inputs, attrs in [
            (11, [x], {"axes": [1]}), (14, [], {}), (14, [x], {}),
            (14, [x, a, value("b", [1])], {}), (14, [value("x", [2, 3], 1), a], {}),
            (14, [x, value("a", [1], 1)], {}), (14, [x, value("a", [])], {}),
            (14, [x, value("a", [1, 1])], {}), (14, [x, value("a", [2])], {}),
            (14, [x, a], {"noop_with_empty_axes": 1}), (14, [x, a], {"keepdims": 2}),
            (14, [x, a], {"axes": [1]}),
        ]:
            with self.subTest(version=version, inputs=len(inputs), attrs=attrs):
                node = h.make_node("ReduceSum", [v.name for v in inputs], ["y"], **attrs)
                self.generate(inputs, [node], [2], version, reject="ReduceSum")
        for axis in [0, -2, 2]:
            axes = h.make_tensor("a", 7, [1], [axis])
            node = h.make_node("ReduceSum", ["x", "a"], ["y"])
            self.generate([x], [node], [2, 1], weights=[axes], reject="ReduceSum")

    def test_constant_axis(self):
        x = value("x", [2, 3])
        node = h.make_node("ReduceSum", ["x", "a"], ["y"])
        for shape, data in [([], [1]), ([1, 1], [1]), ([2], [0, 1]), ([1], [0])]:
            axes = h.make_node("Constant", [], ["a"], value=h.make_tensor("axes", 7, shape, data))
            self.generate([x], [axes, node], [2, 1], reject="ReduceSum")
        empty = h.make_tensor("a", 7, [0], [])
        self.generate([x], [node], [2, 1], weights=[empty], reject="invalid dimension")

    def test_ownership(self):
        node = h.make_node("ReduceSum", ["x", "a"], ["y"])
        root = self.generate([value("x", [2, 3]), value("a", [1])], [node], [2, 1])
        (root / "model" / "sum_test.go").write_text('''package model
import ("slices"; "testing")
func TestOwnership(t *testing.T) {
 p,err:=Load("weights.bin"); if err!=nil{t.Fatal(err)}
 x:=IntTensor{[]int{2,3},[]int64{1,2,3,4,5,6}}
 a:=IntTensor{[]int{1},[]int64{1}}
 y,err:=p.Run(t.Context(),Input{X:x,A:a});if err!=nil{t.Fatal(err)}
 if !slices.Equal(x.Shape,[]int{2,3}) || !slices.Equal(x.Data,[]int64{1,2,3,4,5,6}) ||
    !slices.Equal(a.Shape,[]int{1}) || !slices.Equal(a.Data,[]int64{1}) {t.Fatal("input changed")}
 x.Data[3]=1<<63-1
 if _,err:=p.Run(t.Context(),Input{X:x,A:a});err==nil{t.Fatal("expected overflow")}
 x.Data[3]=4
 x.Data[0]=10
 z,err:=p.Run(t.Context(),Input{X:x,A:a});if err!=nil{t.Fatal(err)}
 z.Y.Shape[0]=1
 if !slices.Equal(z.Y.Data,[]int64{15,15}) || !slices.Equal(y.Y.Data,[]int64{6,15}) ||
    !slices.Equal(y.Y.Shape,[]int{2,1}) {t.Fatal("output changed")}
}
''')
        subprocess.run(["go", "test", "./model"], cwd=root, check=True)
