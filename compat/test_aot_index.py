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


def value(name, shape, kind=1):
    return h.make_tensor_value_info(name, kind, shape)


class TestGather(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.cli = Path(tmp.name) / "onnx2go"
        subprocess.run(["go", "build", "-o", cls.cli, "./cmd/onnx2go"], cwd=ROOT, check=True)

    def generate(self, inputs, output, nodes, version=18, reject=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "go.mod").write_text("module example.org/probe\n\ngo 1.27.0\n")
        model = h.make_model(h.make_graph(nodes, "index", inputs, [output]),
                             opset_imports=[h.make_opsetid("", version)], ir_version=9)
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

    def compare(self, root, inputs, error=None):
        data = json.dumps([dict(Shape=x.shape, Data=x.flatten().tolist()) for x in inputs])
        result = subprocess.run(["go", "run", ".", "model/weights.bin"], cwd=root,
                                input=data, capture_output=True, text=True)
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        session = ort.InferenceSession(str(root / "input.onnx"), providers=["CPUExecutionProvider"])
        feed = {i.name: x for i, x in zip(session.get_inputs(), inputs, strict=True)}
        expected, = session.run(None, feed)
        actual, = json.loads(result.stdout)
        self.assertEqual(tuple(actual["Shape"]), expected.shape)
        np.testing.assert_array_equal(actual["Data"], expected.flatten())

    def test_versions(self):
        for version in (11, 14, 17, 18):
            with self.subTest(version=version):
                ids = np.array(0 if version == 14 else [[-3, 2], [-1, 0]], dtype=np.int64)
                x = np.arange(2 * 3 * 256, dtype=np.float32).reshape(2, 3, 256)
                root = self.generate([value("x", ["b", "n", 256]), value("ids", ids.shape, 7)],
                                     value("y", ["b", *ids.shape, 256]),
                                     [h.make_node("Gather", ["x", "ids"], ["y"], axis=1)], version)
                self.compare(root, [x, ids])

    def test_indices(self):
        root = self.generate([value("x", [2, "n"], 7), value("ids", [2], 7)], value("y", [2, 2], 7),
                             [h.make_node("Gather", ["x", "ids"], ["y"], axis=1)])
        x = np.arange(6, dtype=np.int64).reshape(2, 3)
        self.compare(root, [x, np.array([-3, 2], dtype=np.int64)])
        for i in (-4, 3):
            self.compare(root, [x, np.array([0, i], dtype=np.int64)], "Gather index")

    def test_rank(self):
        node = h.make_node("Gather", ["x", "ids"], ["y"], axis=1)
        ids = value("ids", [], 7)
        for shape in ([], [3]):
            self.generate([value("x", shape), ids], value("y", []), [node], reject="Gather rank")
        cast = h.make_node("Cast", ["a"], ["x"], to=1)
        root = self.generate([value("a", [3], 7), ids], value("y", []), [cast, node])
        self.compare(root, [np.arange(3, dtype=np.int64), np.array(0, dtype=np.int64)], "Gather rank")

    def test_shape_rank(self):
        nodes = [h.make_node("Cast", ["a"], ["b"], to=1),
                 h.make_node("Shape", ["b"], ["x"]),
                 h.make_node("Gather", ["x", "ids"], ["y"], axis=1)]
        self.generate([value("a", [2, 3], 7), value("ids", [], 7)], value("y", [], 7),
                      nodes, reject="Gather rank")

    def test_axis(self):
        args = [value("x", [2, 3]), value("ids", [2], 7)]
        out = value("y", [2, 3])
        for axis in (-1, 2):
            self.generate(args, out, [h.make_node("Gather", ["x", "ids"], ["y"], axis=axis)],
                          reject="unsupported Gather axis")
        sources = []
        for attrs in ({}, {"axis": 0}):
            root = self.generate(args, out, [h.make_node("Gather", ["x", "ids"], ["y"], **attrs)])
            sources.append({p.name: p.read_bytes() for p in (root / "model").iterdir()})
        self.assertEqual(sources[0], sources[1])
        self.assertNotIn("gatherAxisOne.go", sources[0])

    def test_shape_axes(self):
        for unknown in (False, True):
            for dims in ([1], [1, 1]):
                with self.subTest(unknown=unknown, dims=dims):
                    prefix = [h.make_node("Cast", ["a"], ["b"], to=1)] if unknown else []
                    nodes = prefix + [h.make_node("Shape", ["b" if unknown else "a"], ["axes"]),
                                      h.make_node("ReduceMean", ["x", "axes"], ["y"])]
                    inputs = [value("x", ["n", 3]), value("a", dims, 7)]
                    output = value("y", ["n", 1])
                    if not unknown and len(dims) > 1:
                        self.generate(inputs, output, nodes, reject="expected one ReduceMean axis")
                        continue
                    root = self.generate(inputs, output, nodes)
                    x = np.arange(6, dtype=np.float32).reshape(2, 3)
                    self.compare(root, [x, np.ones(dims, dtype=np.int64)],
                                 "expected last axis" if len(dims) > 1 else None)

    def test_shape_sum_axes(self):
        nodes = [h.make_node("Cast", ["a"], ["u"], to=1),
                 h.make_node("Cast", ["b"], ["v"], to=1),
                 h.make_node("Shape", ["u"], ["left"]),
                 h.make_node("Shape", ["v"], ["right"]),
                 h.make_node("Add", ["left", "right"], ["axes"]),
                 h.make_node("ReduceMean", ["x", "axes"], ["y"])]
        inputs = [value("x", [2, 3, 4]), value("a", ["n"], 7), value("b", ["m"], 7)]
        root = self.generate(inputs, value("y", [2, 3, 1]), nodes)
        x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        one = np.ones(1, dtype=np.int64)
        self.compare(root, [x, one, one])
        self.compare(root, [x, one, np.ones(2, dtype=np.int64)], "axis out of range")

    def test_arity(self):
        for inputs in ([], ["x"]):
            node = h.make_node("Gather", inputs, ["y"], axis=1)
            self.generate([value("x", [2, 3])], value("y", [2]), [node], reject="invalid Gather arity")
