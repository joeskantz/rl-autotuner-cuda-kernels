"""Tests for the hybrid's non-learned control, on the pilot table."""

import unittest

from scripts.baselines.portfolio_hill_climbing import portfolio_hill_climb
from scripts.common.shapes import PILOT_SHAPES
from scripts.tuning.env import DEFAULT_START, STOP, apply
from scripts.tuning.table import load_table

TABLE = load_table("data/pilot")
RANKING = [c for c in TABLE.configs()[::997] if c != DEFAULT_START]


def neighbors(config):
    return [n for n in (apply(config, a) for a in range(STOP)) if n is not None and TABLE.has(n)]


class TestPortfolioHillClimbing(unittest.TestCase):
    def test_trace(self):
        for shape in PILOT_SHAPES:
            s = portfolio_hill_climb(TABLE, shape, RANKING, k=5)
            self.assertEqual(s.trace[:6], [DEFAULT_START] + RANKING[:5])
            gflops = {c: TABLE.lookup(shape, c).gflops for c in s.trace}
            # after the portfolio, each measurement is a neighbor of a climb center: a config that was
            # the best so far at some earlier point (a full neighborhood is scanned before moving on)
            for i in range(6, len(s.trace)):
                centers = {max(s.trace[:j], key=gflops.get) for j in range(6, i + 1)}
                self.assertTrue(any(s.trace[i] in neighbors(c) for c in centers), s.trace[i])
            if not s.exhausted:  # stopped at a local optimum: every neighbor measured, none better
                self.assertTrue(all(n in s.cache for n in neighbors(s.best_config)))
                self.assertTrue(all(gflops[n] <= s.best_gflops for n in neighbors(s.best_config)))

    def test_budget(self):
        s = portfolio_hill_climb(TABLE, PILOT_SHAPES[0], RANKING, k=5, budget=8)
        self.assertEqual(s.used, 8)
        with self.assertRaises(ValueError):
            portfolio_hill_climb(TABLE, PILOT_SHAPES[0], RANKING, k=50, budget=50)


if __name__ == "__main__":
    unittest.main()
