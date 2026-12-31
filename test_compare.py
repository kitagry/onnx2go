import unittest

from compare import check, summarize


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
