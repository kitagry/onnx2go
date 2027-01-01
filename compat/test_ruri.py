import unittest

import numpy as np

from ruri import compare, rank


class TestRetrieval(unittest.TestCase):
    def test_mask(self):
        y = np.array([[[1, 1], [0, 0]], [[1, 0], [0, 2]], [[-1, 0], [100, 100]]], np.float32)
        mask = np.array([[1, 0], [1, 1], [1, 0]])
        pooled, scores, order = rank(y, mask)
        np.testing.assert_array_equal(pooled, [[1, 1], [.5, 1], [-1, 0]])
        np.testing.assert_allclose(scores, [3 / np.sqrt(10), -1 / np.sqrt(2)], atol=1e-6)
        np.testing.assert_array_equal(order, [0, 1])

    def test_all_positions(self):
        ref = np.ones((2, 7, 768), np.float32)
        mask = np.ones((2, 7), np.int64)
        mask[-1, -1] = 0
        for bad in (np.nan, np.inf, 2):
            value = ref.copy()
            value[-1, -1, 0] = bad
            with self.assertRaises(AssertionError):
                compare(value, ref, mask)
            with self.assertRaises(AssertionError):
                compare(ref, value, mask)
        with self.assertRaises(AssertionError):
            compare(ref.reshape(1, 14, 768), ref, mask)
