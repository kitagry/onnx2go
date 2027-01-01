import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
from onnx import TensorProto, helper

from probe import build, compare, probe


class Compatibility(unittest.TestCase):
    def test_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cli = build(root)
            path = root / "sample.onnx"
            pin = {"opsets": {"": 17}, "sha256": "bad"}
            self.assertEqual(probe(cli, path, pin)["fetch"], "fail")
            path.write_bytes(b"invalid")
            pin["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(probe(cli, path, pin)["parse"], "fail")

            def run(op):
                def value(name):
                    return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 4])

                graph = helper.make_graph([helper.make_node(op, ["input"], ["output.1"])],
                                          "tiny", [value("input")], [value("output.1")])
                model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)],
                                          ir_version=8)
                path.write_bytes(model.SerializeToString())
                pin["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                return probe(cli, path, pin)

            result = run("Sin")
            self.assertEqual(result["generate"], "fail")
            self.assertEqual(result["import"], "not run")
            self.assertEqual(result["ort"], "not run")
            result = run("Relu")
            self.assertEqual(result["ort"], "pass", result)
            pin["sha256"] = "bad"
            self.assertEqual(probe(cli, path, pin)["fetch"], "fail")

    def test_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cli = build(root)
            path = root / "image.onnx"
            x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 28, 28])
            y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 784])
            for cols in (783, 784):
                shape = helper.make_tensor("shape", TensorProto.INT64, [2], [1, cols])
                node = helper.make_node("Reshape", ["input", "shape"], ["output"], allowzero=1)
                graph = helper.make_graph([node], "image", [x], [y], [shape])
                model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)],
                                          ir_version=8)
                path.write_bytes(model.SerializeToString())
                pin = {"opsets": {"": 17}, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                result = probe(cli, path, pin)
                if cols == 783:
                    self.assertEqual(result["generate"], "fail")
                else:
                    self.assertEqual(result["ort"], "pass", result)

    def test_dimensions(self):
        with self.assertRaises(AssertionError):
            compare({"Shape": [1, -1], "Data": [1, 2]}, np.array([[1, 2]]))

    def test_comparison(self):
        for actual in ([[1]], [1.1], [np.inf], [np.nan]):
            with self.assertRaises(AssertionError):
                compare({"Shape": list(np.shape(actual)), "Data": actual}, np.array([1.0]))
