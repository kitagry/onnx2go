import subprocess
import sys
import unittest

from compare import check, read_sample, summarize


class CompareTest(unittest.TestCase):
    def test_metrics(self):
        result = summarize(list(range(1, 21)))
        self.assertEqual((result["p50"], result["p95"]), (10, 19))

    def test_output(self):
        ref = dict(Scores=[1., 0.], Order=[0, 1], Logits=[10., -10.])
        check(ref, dict(ref, Logits=[10.0001, -10.]))
        for bad in (dict(Order=[1, 0]), dict(Scores=[float("nan"), 0.]),
                    dict(Logits=[10., 0.]), dict(Scores=[1.])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check(ref, dict(ref, **bad))

    def test_failure_report(self):
        command = [sys.executable, "-c", "print('FAIL', flush=True); print('invalid weights')"]
        with subprocess.Popen(command, text=True, stdout=subprocess.PIPE) as proc:
            with self.assertRaisesRegex(RuntimeError, "FAIL\ninvalid weights"):
                read_sample(proc)
