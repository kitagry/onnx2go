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
ATTRS = dict(axis=-1, stash_type=1, epsilon=1e-5)


class TestSimplified(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.cli = Path(tmp.name) / "onnx2go"
        subprocess.run(["go", "build", "-o", cls.cli, "./cmd/onnx2go"], cwd=ROOT, check=True)

    def generate(self, shape, scale, *, attrs=ATTRS, version=14, types=(1, 1), extra=False, reject=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "go.mod").write_text("module example.org/probe\n\ngo 1.27.0\n")
        inputs = [h.make_tensor_value_info(name, kind, dims)
                  for name, kind, dims in zip(("x", "scale"), types, (shape, scale))]
        outputs = [h.make_tensor_value_info("y", 1, shape)]
        if extra:
            outputs.append(h.make_tensor_value_info("inv", 1, [2, 1]))
        node = h.make_node("SimplifiedLayerNormalization", [v.name for v in inputs],
                           [v.name for v in outputs], **attrs)
        graph = h.make_graph([node], "rms", inputs, outputs)
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", version)], ir_version=9)
        onnx.save(model, root / "input.onnx")
        result = subprocess.run([self.cli, "generate", "input.onnx", "--aot", "--output", "model"],
                                cwd=root, capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, not reject, result.stderr)
        self.assertEqual((root / "model").exists(), not reject)
        if reject:
            self.assertNotIn("panic:", result.stderr)
        return root

    def compare(self, root, x, scale, mismatch=False):
        (root / "main.go").write_bytes((ROOT / "compat/main.go.txt").read_bytes())
        data = json.dumps([dict(Shape=t.shape, Data=t.flatten().tolist()) for t in (x, scale)])
        result = subprocess.run(["go", "run", ".", "model/weights.bin"], cwd=root,
                                input=data, capture_output=True, text=True)
        if mismatch:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("SimplifiedLayerNormalization scale", result.stderr)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        session = ort.InferenceSession(str(root / "input.onnx"), providers=["CPUExecutionProvider"])
        expected, = session.run(None, {"x": x, "scale": scale})
        actual, = json.loads(result.stdout)
        self.assertEqual(tuple(actual["Shape"]), expected.shape)
        np.testing.assert_allclose(actual["Data"], expected.flatten(), atol=1e-5, rtol=1e-4, equal_nan=False)

    def test_rows(self):
        x = np.linspace(-3, 3, 6 * 256, dtype=np.float32).reshape(2, 3, 256)
        x[0, 0] = 2
        x[0, 1] = 0
        x[0, 2] *= 1e-6
        scale = np.linspace(-2, 2, 256, dtype=np.float32)
        self.compare(self.generate(x.shape, scale.shape), x, scale)
        self.compare(self.generate([3], [3], attrs=dict(ATTRS, epsilon=0.125)), x[0, 0, :3], scale[:3])

    def test_dynamic(self):
        root = self.generate(["b", "n"], ["m"])
        for n in (1, 7, 32):
            x = np.arange(2 * n, dtype=np.float32).reshape(2, n)
            self.compare(root, x, np.ones(n, dtype=np.float32))
        self.compare(root, x, np.ones(1, dtype=np.float32), mismatch=True)

    def test_reject(self):
        cases = [dict(version=v) for v in (11, 17, 18)]
        cases += [dict(types=t) for t in ((1,), (7, 1), (1, 7))]
        cases += [dict(extra=True), dict(attrs=dict(ATTRS, axis=1)), dict(attrs=dict(ATTRS, stash_type=10)),
                  dict(attrs=dict(ATTRS, other=1))]
        cases += [dict(attrs={k: v for k, v in ATTRS.items() if k != key}) for key in ATTRS]
        cases += [dict(attrs=dict(ATTRS, epsilon=v)) for v in (0., -1., float("inf"), float("nan"), 1)]
        for case in cases:
            with self.subTest(case=case):
                self.generate([2, 3], [3], reject=True, **case)
        for x, scale in (([], [1]), ([2, 3], []), ([2, 3], [1, 3]), ([2, 3], [2])):
            with self.subTest(x=x, scale=scale):
                self.generate(x, scale, reject=True)

    def test_reduction(self):
        root = self.generate(["b", "n"], ["n"])
        for width in (256, 8192):
            for large in (4096, 2.0 ** 63, 2.0 ** 65):
                with self.subTest(width=width, large=large):
                    x = np.ones((2, width), dtype=np.float32)
                    x[0, 0] = x[1, -1] = large
                    if large == 2.0 ** 63:
                        x[:, :8] = large
                    self.compare(root, x, np.ones(width, dtype=np.float32))

    def test_reduction_order(self):
        root = self.generate(["b", "n"], ["n"])
        for width in (256, 65536):
            with self.subTest(width=width):
                if width == 256:
                    x = np.zeros((2, width), dtype=np.float32)
                    x[:, ::16] = 2.0 ** 51
                    x[:, 0] = np.nextafter(np.float32(2.0 ** 64), np.float32(0))
                else:
                    x = np.ones((2, width), dtype=np.float32)
                    x[:, 0] = 4096
                x[1] = x[1, ::-1].copy()
                self.compare(root, x, np.ones(width, dtype=np.float32))

    def test_reduction_tails(self):
        root = self.generate(["b", "n"], ["n"])
        rng = np.random.default_rng(45)
        for n in (7, 8, 9, 15, 16, 17, 19, 20, 23, 24, 31, 32, 33):
            with self.subTest(width=n):
                x = rng.normal(size=(n, n)).astype(np.float32)
                np.fill_diagonal(x, 4096)
                self.compare(root, x, rng.normal(size=n).astype(np.float32))
