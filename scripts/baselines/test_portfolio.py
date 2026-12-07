import unittest
from types import SimpleNamespace

from scripts.baselines.portfolio import build_rankings, portfolio
from scripts.common.shapes import Shape
from scripts.tuning.env import DEFAULT_START


class TestPortfolio(unittest.TestCase):
    def test_training_rankings_and_unseen_shape_trace(self):
        start = DEFAULT_START
        a, b, c, d = [start._replace(BM=bm, VEC=1) for bm in (16, 32, 64, 128)]
        decode1, decode2, prefill = Shape(1, 16, 16), Shape(1, 32, 32), Shape(512, 16, 16)
        unseen = Shape(1, 64, 64)
        # Only training shapes expose full columns. The unseen shape exposes a paid lookup.
        training = {decode1: (100, 90, 100, 88, 88), decode2: (1000, 900, 890, 1000, 1000),
                    prefill: (10, 1, 2, 8, 10)}
        measured = []

        class Table:
            def configs(self):
                return (start, a, b, c, d)

            def gflops(self, shape):
                return training[shape]

            def best_gflops(self, shape):
                return max(training[shape])

            def lookup(self, shape, config):
                measured.append((shape, config))
                return SimpleNamespace(gflops=1.0)

        table = Table()
        rankings = build_rankings(table, [decode1, decode2, prefill])
        # a reaches exactly 90% twice. b beats c on normalized throughput
        # even though c has the larger raw total. c and d tie exactly.
        self.assertEqual(rankings[1], [a, b, c, d])
        self.assertEqual(rankings[512], [d, c, b, a])
        session = portfolio(table, unseen, rankings, budget=3)
        self.assertEqual(session.trace, [start, a, b])
        self.assertEqual(measured, [(unseen, config) for config in session.trace])
        self.assertTrue(session.exhausted)
