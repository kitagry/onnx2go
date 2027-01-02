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


class TestReshape(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.cli = Path(tmp.name) / "onnx2go"
        subprocess.run(["go", "build", "-o", cls.cli, "./cmd/onnx2go"],
                       cwd=ROOT, check=True)

    def check(self, version=18, dims=(3, 2), source="initializer", allow=1,
              reject=False, mismatch=False, rank=None, kind=7):
        inputs = [h.make_tensor_value_info("x", 1, ["m", 3])]
        y = h.make_tensor_value_info("y", 1, ["p", "q"])
        nodes, weights = [], []
        shape = [len(dims)] if rank is None else rank
        value = h.make_tensor("shape", kind, shape, dims)
        if source == "constant":
            nodes.append(h.make_node("Constant", [], ["shape"], value=value))
        elif source == "concat":
            weights.extend([h.make_tensor("index", 7, [1], [0]),
                            h.make_tensor("width", 7, [1], [3])])
            nodes.extend([h.make_node("Shape", ["x"], ["size"]),
                          h.make_node("Gather", ["size", "index"], ["batch"]),
                          h.make_node("Concat", ["batch", "width"], ["shape"], axis=0)])
        else:
            if source != "input":
                weights.append(value)
            if source != "initializer":
                inputs.append(h.make_tensor_value_info("shape", kind, shape))
        attrs = {} if allow is None else {"allowzero": allow}
        nodes.append(h.make_node("Reshape", ["x", "shape"], ["y"], **attrs))
        graph = h.make_graph(nodes, "reshape", inputs, [y], weights)
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", version)], ir_version=9)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "go.mod").write_text("module example.org/probe\n\ngo 1.27.0\n")
            onnx.save(model, root / "input.onnx")
            result = subprocess.run([self.cli, "generate", "input.onnx", "--aot", "--output", "model"],
                                    cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode == 0, not reject, result.stderr)
            self.assertEqual((root / "model").exists(), not reject)
            if reject:
                return
            onnx.checker.check_model(model)
            (root / "main.go").write_bytes((ROOT / "compat/main.go.txt").read_bytes())
            x = np.arange(6, dtype=np.float32).reshape(2, 3)
            data = json.dumps([dict(Shape=x.shape, Data=x.flatten().tolist())])
            run = subprocess.run(["go", "run", ".", "model/weights.bin"], cwd=root,
                                 input=data, capture_output=True, text=True)
            if mismatch:
                self.assertNotEqual(run.returncode, 0)
                self.assertIn("Reshape size", run.stderr)
                return
            self.assertEqual(run.returncode, 0, run.stderr)
            actual, = json.loads(run.stdout)
            session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
            expected, = session.run(None, {"x": x})
            self.assertEqual(tuple(actual["Shape"]), expected.shape)
            np.testing.assert_array_equal(actual["Data"], expected.flatten())

    def test_positive(self):
        for version in (14, 17, 18):
            for source in ("initializer", "constant"):
                with self.subTest(version=version, source=source):
                    self.check(version, source=source)

    def test_copy_and_infer(self):
        for version, allow in ((11, None), (14, 0), (17, None), (18, 0)):
            self.check(version, (0, -1), allow=allow)

    def test_reject(self):
        self.check(11, reject=True)
        for source in ("initializer", "constant"):
            for dims in ((0, 3), (2, -1), (-2, 3), (1 << 31, 1), (1 << 29, 3)):
                self.check(dims=dims, source=source, reject=True)
        for source in ("input", "override", "concat"):
            self.check(source=source, reject=True)
        self.check(rank=[1, 2], reject=True)
        self.check(kind=1, reject=True)
        self.check(allow=2, reject=True)

    def test_mismatch(self):
        self.check(dims=(2, 4), mismatch=True)
