import unittest
import numpy as np
from train import simulate, metrics


class TrainingTests(unittest.TestCase):
    def test_history_is_strictly_prior(self):
        x, y, days = simulate(4, 10)
        for day in range(4):
            expected = (1 + y[:day*10].reshape(day, 10).sum(axis=0)) / (5 + day)
            np.testing.assert_allclose(x[days == day, 0], expected)

    def test_future_cannot_change_prefix(self):
        for prefix, full in zip(simulate(3, 25), simulate(8, 25)):
            np.testing.assert_array_equal(prefix, full[:75])

    def test_perfect_ranking(self):
        y = np.array([0]*9 + [1])
        result = metrics(y, y)
        self.assertEqual(result["precision_top_decile"], 1)
        self.assertEqual(result["brier"], 0)
