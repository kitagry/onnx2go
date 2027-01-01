import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from onnx import TensorProto, helper

from probe import HERE, reference
from regression import check, select, status


class Regression(unittest.TestCase):
    def test_outputs(self):
        def value(name):
            return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 2])

        graph = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])],
                                  "identity", [value("x")], [value("y")])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)],
                                  ir_version=8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "identity.onnx"
            path.write_bytes(model.SerializeToString())
            feed = {"x": np.array([[0, 1]], dtype=np.float32)}
            good = {"Shape": [1, 2], "Data": [9e-6, 1.000109]}
            self.assertIn("y", reference(path, feed, [good]))
            for output in ([], [good, good], [dict(good, Shape=[2, 1])],
                           [dict(good, Data=[np.nan, 1])], [dict(good, Data=[0, np.inf])],
                           [dict(good, Data=[1.1e-5, 1])], [dict(good, Data=[0, 1.000111])]):
                with self.subTest(output=output), self.assertRaises((AssertionError, ValueError)):
                    reference(path, feed, output)

    def test_required(self):
        pins = json.loads((HERE / "models.json").read_text())
        selected = select(pins)
        self.assertCountEqual([p["repo"] for p in selected], [
            "BAAI/bge-small-en-v1.5",
            "Ritual-Net/iris-classification",
            "answerdotai/ModernBERT-base",
            "donaldsebleung/fashion-mnist-mlp",
            "hotchpotch/japanese-reranker-xsmall-v2",
            "hotchpotch/static-embedding-japanese",
            "intfloat/multilingual-e5-small",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            "tsilva/mnist-classifier-mlp",
        ])
        for repo in ("BAAI/bge-small-en-v1.5", "answerdotai/ModernBERT-base", "hotchpotch/static-embedding-japanese"):
            without_tokenizer = [dict(p) for p in selected]
            next(p for p in without_tokenizer if p["repo"] == repo).pop("tokenizer_sha256")
            with self.assertRaises(ValueError):
                select(without_tokenizer)
        for invalid in (selected[1:], selected + selected[:1],
                        [dict(selected[0], revision="main"), *selected[1:]],
                        [dict(selected[0], license=""), *selected[1:]],
                        [dict(selected[0], sha256="bad"), *selected[1:]]):
            with self.assertRaises(ValueError):
                select(invalid)

    @patch("subprocess.run")
    def test_download_failure(self, run):
        pin = select(json.loads((HERE / "models.json").read_text()))[0]
        run.side_effect = subprocess.CalledProcessError(22, "curl")
        result = check(Path("cli"), pin, None)
        self.assertIn("https://huggingface.co/{repo}/resolve/{revision}/{path}".format(**pin),
                      run.call_args.args[0])
        self.assertEqual(result["fetch"], "fail")
        self.assertEqual(result["parse"], "not run")
        self.assertEqual(status([result]), 2)
        run.side_effect = FileNotFoundError(2, "No such file")
        self.assertEqual(status([check(Path("cli"), pin, None)]), 2)

    @patch("subprocess.run")
    def test_static_tokenizer_download(self, run):
        pin = next(p for p in json.loads((HERE / "models.json").read_text())
                   if p["repo"] == "hotchpotch/static-embedding-japanese")
        run.side_effect = [None, subprocess.CalledProcessError(22, "curl")]
        result = check(Path("cli"), pin, None)
        self.assertEqual(result["fetch"], "fail")
        self.assertEqual(run.call_args.args[0][-1],
                         "https://huggingface.co/{repo}/resolve/{revision}/0_StaticEmbedding/tokenizer.json".format(**pin))

    def test_exit_status(self):
        passed = {"fetch": "pass", "ort": "pass"}
        self.assertEqual(status([passed]), 0)
        self.assertEqual(status([dict(passed, ort="fail"), passed]), 1)
        self.assertEqual(status([dict(passed, ort="not run")]), 1)
        self.assertEqual(status([{"fetch": "fail", "ort": "not run"}, passed]), 2)
