import unittest
from types import SimpleNamespace

from scripts.baselines.hill_climbing import hill_climb
from scripts.common.seeds import run_rng
from scripts.common.shapes import Shape
from scripts.tuning.env import DEFAULT_START


class ChainTable:
    """Only SPLITK varies. A lookup counts as a physical measurement."""
    def __init__(self, speeds):
        self.speeds = {DEFAULT_START._replace(SPLITK=k): speed
                       for k, speed in zip((1, 2, 4, 8), speeds, strict=True)}
        self.lookups = []

    def configs(self):
        return tuple(self.speeds)

    def has(self, config):
        return config in self.speeds

    def lookup(self, shape, config):
        self.lookups.append(config)
        return SimpleNamespace(gflops=self.speeds[config])


class TestHillClimbing(unittest.TestCase):
    shape = Shape(1, 512, 512)

    def test_ascending_chain(self):
        table = ChainTable([1, 2, 3, 4])
        s = hill_climb(table, self.shape, 100, restart_after=0, budget=4)
        self.assertEqual(s.trace, list(table.configs()))
        self.assertEqual(s.history, [1, 2, 3, 4])
        self.assertEqual(table.lookups, s.trace)

    def test_plateau_restarts_and_spends_remaining_budget(self):
        # A tie at SPLITK=2 must leave the first climb. Across seeds the
        # restart can jump from the starting config straight to SPLITK=8.
        thirds = set()
        for seed in range(10):
            table = ChainTable([3, 3, 2, 1])
            s = hill_climb(table, self.shape, seed, restart_after=0, budget=4)
            self.assertEqual(s.history, [3] * 4)
            self.assertEqual(table.lookups, s.trace)
            self.assertEqual(len(set(s.trace)), 4)
            thirds.add(s.trace[2].SPLITK)
        self.assertEqual(thirds, {4, 8})

    def test_one_measurement_per_climb(self):
        table = ChainTable([1, 2, 3, 4])
        rng = run_rng(101, self.shape)
        remaining = list(table.configs()[1:])
        expected = [DEFAULT_START]
        while remaining:
            config = rng.choice(remaining)
            expected.append(config)
            remaining.remove(config)
        s = hill_climb(table, self.shape, 101, restart_after=1, budget=4)
        self.assertEqual(s.trace, expected)
        self.assertEqual(table.lookups, s.trace)
