"""Tests for the shared shape lists, seeds, results files and primary score.

  python3 -m scripts.tuning.test_results
"""

import random
import tempfile
import unittest
from pathlib import Path

from scripts.common.seeds import FINAL_SEEDS, TUNING_SEEDS, run_rng
from scripts.common.shapes import TRAIN_SHAPES, TUNE_TRAIN_SHAPES, VAL_SHAPES, Shape
from scripts.tuning.env import DEFAULT_START
from scripts.tuning.results import (primary_score, read_results, run_record, score_session,
                                    write_results)
from scripts.tuning.session import Session
from scripts.tuning.table import ROOT, load_table

TABLE = load_table(ROOT / "data" / "pilot")
DECODE = Shape(1, 4096, 1024)


def finished_session(seed, n=10):
    s = Session(TABLE, DECODE, 50)
    s.measure(DEFAULT_START)
    for c in run_rng(seed, DECODE).sample(TABLE.configs(), n - 1):
        s.measure(c)
    return s


class TestShapes(unittest.TestCase):
    def test_split(self):
        self.assertEqual((len(TUNE_TRAIN_SHAPES), len(VAL_SHAPES)), (20, 10))
        self.assertEqual(set(TUNE_TRAIN_SHAPES) | set(VAL_SHAPES), set(TRAIN_SHAPES))
        self.assertFalse(set(TUNE_TRAIN_SHAPES) & set(VAL_SHAPES))
        # every validation shape is a width-1024 layer
        self.assertTrue(all(1024 in (s.N, s.K) for s in VAL_SHAPES))


class TestSeeds(unittest.TestCase):
    def test_sets(self):
        self.assertEqual(len(set(FINAL_SEEDS)), 30)
        self.assertEqual(len(TUNING_SEEDS), 5)
        self.assertFalse(set(TUNING_SEEDS) & set(FINAL_SEEDS))

    def test_run_rng(self):
        a = [run_rng(7, DECODE).random() for _ in range(2)]
        self.assertEqual(a[0], a[1])  # same (seed, shape) -> same stream
        self.assertNotEqual(run_rng(7, DECODE).random(), run_rng(8, DECODE).random())
        self.assertNotEqual(run_rng(7, DECODE).random(), run_rng(7, Shape(512, 4096, 1024)).random())
        # fixed value: the stream must not change between machines or Python runs
        self.assertEqual(run_rng(0, Shape(1, 1, 1)).random(), random.Random("0-1x1x1").random())


class TestPrimaryScore(unittest.TestCase):
    def test_values(self):
        self.assertEqual(primary_score([], 100.0), 0.0)
        self.assertAlmostEqual(primary_score([100.0] * 50, 100.0), 1.0)
        # 1 measurement at 50%, then 49 at 100%
        self.assertAlmostEqual(primary_score([50.0] + [100.0] * 49, 100.0), (0.5 + 49) / 50)

    def test_stopped_run_keeps_final_best(self):
        self.assertAlmostEqual(primary_score([50.0, 80.0], 100.0), (0.5 + 0.8 * 49) / 50)
        self.assertAlmostEqual(primary_score([80.0], 100.0, budget=4), 0.8)

    def test_over_budget_rejected(self):
        with self.assertRaises(ValueError):
            primary_score([1.0] * 51, 100.0)

    def test_session(self):
        s = finished_session(0)
        expected = sum(s.history + [s.history[-1]] * 40) / (50 * TABLE.best_gflops(DECODE))
        self.assertAlmostEqual(score_session(s), expected)
        self.assertTrue(0 < score_session(s) <= 1)


class TestResultsFile(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "validation" / "random_search.json"

    def tearDown(self):
        self.dir.cleanup()

    def test_round_trip(self):
        runs = [run_record(finished_session(seed), seed) for seed in TUNING_SEEDS]
        write_results(self.path, "random_search", "validation", runs, table="pilot", setting={"x": 1})
        data = read_results(self.path)
        self.assertEqual((data["method"], data["split"], data["table"], data["budget"]),
                         ("random_search", "validation", "pilot", 50))
        self.assertEqual(data["setting"], {"x": 1})
        self.assertIn("git_commit", data["provenance"])
        self.assertEqual(len(data["runs"]), 5)
        r = data["runs"][0]
        self.assertEqual((r["shape"], r["seed"]), ("1x4096x1024", 100))
        self.assertEqual(r["configs"][0], str(DEFAULT_START))
        self.assertEqual(len(r["history"]), len(r["configs"]))
        # the score from the file matches the score from the session
        self.assertAlmostEqual(primary_score(r["history"], TABLE.best_gflops(DECODE)),
                               score_session(finished_session(100)))

    def test_refuses_overwrite(self):
        runs = [run_record(finished_session(0), 0)]
        write_results(self.path, "portfolio", "test", runs)
        with self.assertRaises(FileExistsError):
            write_results(self.path, "portfolio", "test", runs)
        write_results(self.path, "portfolio", "test", runs, force=True)

    def test_rejects_bad_input(self):
        runs = [run_record(finished_session(0), 0)]
        with self.assertRaises(ValueError):
            write_results(self.path, "grid_search", "test", runs)
        with self.assertRaises(ValueError):
            write_results(self.path, "portfolio", "train", runs)
        with self.assertRaises(ValueError):
            write_results(self.path, "portfolio", "test", runs, budget=5)  # history of 10


if __name__ == "__main__":
    unittest.main()
