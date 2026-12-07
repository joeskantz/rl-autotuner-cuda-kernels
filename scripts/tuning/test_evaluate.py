"""Tests for evaluate.py's statistics, on made-up runs.

  uv run python -m scripts.tuning.test_evaluate
"""

import unittest
from types import SimpleNamespace

import numpy as np

from scripts.common.shapes import Shape
from scripts.tuning.evaluate import Method, holm, verdict

SHAPES = [Shape(1, 64, 64), Shape(512, 64, 64)]
TABLE = SimpleNamespace(best_gflops=lambda s: 100.0)


def method(name, histories, seeds=(1, 2)):
    runs = [{"seed": seed, "shape": str(s), "history": h} for seed, row in zip(seeds, histories)
            for s, h in zip(SHAPES, row)]
    return Method(name, {"setting": {}, "runs": runs}, SHAPES, seeds, TABLE, np.random.default_rng(0))


class TestEvaluate(unittest.TestCase):
    def test_metrics(self):
        m = method("ppo_counters", [[[50, 95], [80] * 50], [[100], [10, 20]]])
        np.testing.assert_array_equal(m.n90, [[2, 51], [1, 51]])   # never reached: 51
        np.testing.assert_array_equal(m.n95, [[2, 51], [1, 51]])
        self.assertAlmostEqual(m.score[0, 0], (0.5 + 0.95 * 49) / 50)  # stopped run keeps its best
        np.testing.assert_allclose(m.at(1), [[0.5, 0.8], [1.0, 0.1]])
        point, samples = m.estimate(m.n90.astype(float), np.array([True, True]), unit_median=True)
        self.assertEqual(point, ((2 + 51) / 2 + (1 + 51) / 2) / 2)
        self.assertEqual(samples.shape, (10_000,))

    def test_deterministic_method_has_no_interval(self):
        runs = [{"seed": None, "shape": str(s), "history": [90.0]} for s in SHAPES]
        m = Method("portfolio", {"setting": {}, "runs": runs}, SHAPES, (1, 2), TABLE, np.random.default_rng(0))
        point, samples = m.estimate(m.score, np.array([True, True]))
        self.assertTrue(np.all(samples == point))

    def test_missing_run_is_an_error(self):
        with self.assertRaises(SystemExit):
            method("random_search", [[[1.0], [1.0]], [[1.0]]])

    def test_holm_and_verdict(self):
        np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        self.assertEqual(verdict(np.array([1.0, 2.0]), higher_is_better=True), "beats")
        self.assertEqual(verdict(np.array([1.0, 2.0]), higher_is_better=False), "loses")
        self.assertEqual(verdict(np.array([-1.0, 2.0]), higher_is_better=True), "matches")


if __name__ == "__main__":
    unittest.main()
