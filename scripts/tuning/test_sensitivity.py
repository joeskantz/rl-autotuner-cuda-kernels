"""Tests for the sensitivity report (on the committed validation and test results).

  uv run python -m scripts.tuning.test_sensitivity
"""

import unittest

import numpy as np

from scripts.common.seeds import TUNING_SEEDS
from scripts.tuning.results import read_results
from scripts.tuning.sensitivity import report, settings, t_interval
from scripts.tuning.table import ROOT, load_table


class TestSensitivity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = settings(load_table(ROOT / "data" / "full"))

    def test_t_interval(self):
        mean, half = t_interval([1.0, 2.0, 3.0])  # sd 1, n 3: t(0.975, 2) = 4.303
        self.assertAlmostEqual(mean, 2.0)
        self.assertAlmostEqual(half, 4.302653 / np.sqrt(3), places=5)

    def test_grid_is_complete(self):
        self.assertEqual(set(self.grid), {"ppo_counters", "ppo_no_counters", "ppo_neighbor_bits", "ppo_hybrid"})
        for rows in self.grid.values():
            self.assertEqual(len(rows), 10)  # 5 λ × 2 networks
            self.assertTrue(all(len(scores) == len(TUNING_SEEDS) for _, scores in rows))

    def test_chosen_setting_is_the_final_one(self):
        text = report(self.grid)
        for name, rows in self.grid.items():
            final = read_results(ROOT / "results" / "test" / f"{name}.json")["setting"]
            best = max(rows, key=lambda r: r[1].mean())[0]
            self.assertEqual(best, final)
        self.assertEqual(text.count("| chosen |"), 4)


if __name__ == "__main__":
    unittest.main()
