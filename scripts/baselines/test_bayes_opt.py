import unittest
from types import SimpleNamespace

import numpy as np

from scripts.baselines.bayes_opt import bayes_opt, expected_improvement
from scripts.common.shapes import Shape
from scripts.tuning.env import DEFAULT_START


class TestBayesOpt(unittest.TestCase):
    def test_expected_improvement_and_zero_variance(self):
        # At the incumbent, positive uncertainty alone gives positive improvement.
        got = expected_improvement(np.array([2., 1., 3., 2.]), np.array([1., 0., 0., 0.]), 2.)
        np.testing.assert_allclose(got, [1 / np.sqrt(2 * np.pi), 0., 1., 0.])

    def test_only_queries_distinct_paid_measurements(self):
        class Table:
            def __init__(self):
                self.trace = []

            def configs(self):
                return tuple(DEFAULT_START._replace(BM=b, TN=t) for b in (32, 64, 128) for t in (4, 8))

            def lookup(self, shape, config):
                self.trace.append(config)
                return SimpleNamespace(gflops=config.BM / config.TN)

        def run():
            table = Table()
            session = bayes_opt(table, Shape(1, 512, 512), 100, 2, 1.0, budget=5)
            self.assertEqual(table.trace, session.trace)
            self.assertEqual(table.trace[0], DEFAULT_START)
            self.assertEqual(len(set(table.trace)), 5)
            self.assertEqual(session.used, 5)
            return session.trace

        self.assertEqual(run(), run())
