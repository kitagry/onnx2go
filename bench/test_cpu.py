import math
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import cpu
from cpu import check, engines, summarize


class Comparison(unittest.TestCase):
    def test_order(self):
        self.assertEqual([engines(i) for i in range(4)], [("go", "ort"), ("ort", "go")] * 2)

    def test_metrics(self):
        self.assertEqual(summarize(dict(ms=list(range(101, 1, -1)), seconds=2)), (51, 96, 50, 99))
        for ms in ([], [0], [math.nan], [math.inf]):
            with self.assertRaises(ValueError):
                summarize(dict(ms=ms, seconds=2))

    def test_check(self):
        ref = dict(ids=[1, 2], mask=[1, 1], n=1, values=[1.0, 2.0], scores=[0.7, 0.8], order=[0, 1])
        check("rank", dict(ref, values=[1.0001, 2.0]), ref)
        for k, v in (
            ("ids", [2, 1]),
            ("mask", [1, 0]),
            ("n", 2),
            ("values", []),
            ("values", [1.001, 2.0]),
            ("scores", [math.inf, 0.8]),
            ("order", [1, 0]),
        ):
            with self.assertRaises(ValueError):
                check("rank", dict(ref, **{k: v}), ref)

    def test_shape(self):
        ref = dict(ids=[1, 2], mask=[1, 1], n=1, values=[1.0, 2.0], scores=[0.7, 0.8], order=[1, 0])
        check("rank", ref, ref)
        for bad in (
            dict(ref, values=[]),
            dict(ref, mask=[]),
            dict(ref, n=0),
            dict(ref, scores=[]),
            dict(ref, order=[1, 1]),
        ):
            with self.assertRaises(ValueError):
                check("rank", bad, bad)

    def test_nested_module(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp) / "go.mod"
            parent.write_text("module example.org/parent\n\ngo 1.27.0\n")
            work = parent.parent / "work"
            work.mkdir()
            cpu.init_module(work)
            mod = subprocess.check_output(
                ["go", "env", "GOMOD"], cwd=work, env=dict(os.environ, GOWORK="off"), text=True
            )
            self.assertEqual(Path(mod.strip()), work / "go.mod")
            self.assertIn("onnxruntime_go", (work / "go.mod").read_text())
            self.assertNotIn("onnxruntime_go", parent.read_text())
