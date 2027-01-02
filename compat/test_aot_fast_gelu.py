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
MS = "com.microsoft"
IMPORTS = (("", 14), (MS, 1))
UNUSED = (("ai.onnx.ml", 5), ("ai.onnx.training", 1), ("ai.onnx.preview.training", 1),
          ("com.microsoft.experimental", 1), ("com.microsoft.nchwc", 1), ("org.pytorch.aten", 1))


def graph(domain=MS, op="FastGelu", kind=1, bias=False, extra=False, **attrs):
    x = h.make_tensor_value_info("x", kind, ["b", "n"])
    y = h.make_tensor_value_info("y", kind, ["b", "n"])
    node = h.make_node(op, ["x", "x"] if bias else ["x"], ["y", "aux"] if extra else ["y"],
                       domain=domain, **attrs)
    return h.make_graph([node], "activation", [x], [y])


def fused_graph():
    g = graph()
    g.node[0].output[0] = "a"
    for name, values in (("scale", [1., 2., 3.]), ("bias", [0., 1., 2.]),
                         ("power", [2.]), ("eps", [1e-5])):
        g.initializer.append(h.make_tensor(name, 1, [] if len(values) == 1 else [3], values))
    for op, inputs, output in (
        ("ReduceMean", ["a"], "mean"), ("Sub", ["a", "mean"], "d"),
        ("Pow", ["d", "power"], "sq"), ("ReduceMean", ["sq"], "v"),
        ("Add", ["v", "eps"], "sum"), ("Sqrt", ["sum"], "root"),
        ("Div", ["d", "root"], "z"), ("Mul", ["z", "scale"], "scaled"),
        ("Add", ["scaled", "bias"], "y"),
    ):
        attrs = dict(axes=[-1]) if op == "ReduceMean" else {}
        g.node.append(h.make_node(op, inputs, [output], **attrs))
    return g


class TestFastGelu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.cli = Path(tmp.name) / "onnx2go"
        subprocess.run(["go", "build", "-o", cls.cli, "./cmd/onnx2go"], cwd=ROOT, check=True)

    def generate(self, g, imports=IMPORTS, reject=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "go.mod").write_text("module example.org/probe\n\ngo 1.27.0\n")
        model = h.make_model(g, opset_imports=[h.make_opsetid(*item) for item in imports], ir_version=9)
        onnx.save(model, root / "input.onnx")
        result = subprocess.run([self.cli, "generate", "input.onnx", "--aot", "--output", "model"],
                                cwd=root, capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, not reject, result.stderr)
        self.assertEqual((root / "model").exists(), not reject)
        self.assertNotIn("panic:", result.stderr)
        return root

    def compare(self, root, x):
        (root / "main.go").write_bytes((ROOT / "compat/main.go.txt").read_bytes())
        data = json.dumps([dict(Shape=x.shape, Data=x.flatten().tolist())])
        result = subprocess.run(["go", "run", ".", "model/weights.bin"], cwd=root,
                                input=data, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        session = ort.InferenceSession(str(root / "input.onnx"), providers=["CPUExecutionProvider"])
        expected, = session.run(None, {"x": x})
        actual, = json.loads(result.stdout)
        self.assertEqual(tuple(actual["Shape"]), expected.shape)
        np.testing.assert_allclose(actual["Data"], expected.flatten(), atol=1e-5, rtol=1e-4, equal_nan=False)
        return actual

    def test_dynamic(self):
        root = self.generate(graph())
        self.compare(root, np.array([[-8, -5.001, -5, -4.999, -1e-7, 0, 1e-7, 4.999, 5, 5.001, 8]],
                                    dtype=np.float32))
        self.compare(root, np.linspace(-10, 10, 2048, dtype=np.float32).reshape(2, 1024))

    def test_import_order(self):
        results = []
        x = np.array([[-1, 0, 1], [1, 2, 3]], dtype=np.float32)
        for imports in (IMPORTS, IMPORTS[::-1]):
            root = self.generate(fused_graph(), imports)
            code = (root / "model/model.go").read_text()
            self.assertEqual(code.count(":= fusedLayerNorm("), 1)
            self.assertEqual(code.count(":= fastGelu("), 1)
            results.append((code, self.compare(root, x)))
        self.assertEqual(*results)

    def test_imports(self):
        default, ms = IMPORTS
        for imports in ((), (ms,), (default,), (default, default), (ms, ms),
                        (default, ms, ms), (default, default, ms), (default, ms, ("custom", 1)),
                        (default, (MS, 2)), (default, ("other", 1)),
                        (("", 11), ms), (("", 17), ms), (("", 18), ms)):
            with self.subTest(imports=imports):
                self.generate(graph(), imports, reject=True)
        self.generate(graph(domain="", op="Relu"), reject=True)
        self.generate(graph(domain=""), (default,), reject=True)

    def test_nodes(self):
        for args in (dict(domain=""), dict(domain="custom"), dict(op="Relu"), dict(kind=7),
                     dict(bias=True), dict(extra=True), dict(axis=-1)):
            with self.subTest(args=args):
                self.generate(graph(**args), reject=True)
        g = fused_graph()
        g.node[2].domain = MS
        self.generate(g, reject=True)

    def test_unused_imports(self):
        g = fused_graph()
        x = np.array([[-2, 0, 2], [0.1, 0.2, 0.3]], dtype=np.float32)

        def artifacts(imports):
            root = self.generate(g, imports)
            files = {p.name: p.read_bytes() for p in (root / "model").iterdir()}
            return files, self.compare(root, x)

        baseline = artifacts(IMPORTS)
        for imports in (IMPORTS + UNUSED, (IMPORTS + UNUSED)[::-1], UNUSED[::2] + IMPORTS,
                        (IMPORTS[1], UNUSED[1], IMPORTS[0])):
            with self.subTest(imports=imports):
                self.assertEqual(artifacts(imports), baseline)

    def test_unused_constraints(self):
        default, ms = IMPORTS
        for domain, version in UNUSED:
            with self.subTest(domain=domain):
                item = (domain, version)
                self.generate(graph(), IMPORTS + (item, item), reject=True)
                self.generate(graph(), IMPORTS + ((domain, version + 1),), reject=True)
                self.generate(graph(domain="", op="Relu"), (default, item), reject=True)
                self.generate(graph(domain="", op="Relu"), (default, ms, item), reject=True)
                g = fused_graph()
                g.node[2].domain = domain
                self.generate(g, IMPORTS + UNUSED, reject=True)
        self.generate(graph(), IMPORTS + UNUSED + (("custom", 1),), reject=True)
