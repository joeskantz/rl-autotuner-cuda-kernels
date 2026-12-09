"""Tests for the table loader, Session and TuningEnv, on the pilot table.

  python3 -m scripts.tuning.test_tuning
"""

import csv
import math
import random
import shutil
import tempfile
import unittest
from pathlib import Path

from scripts.common.shapes import PILOT_SHAPES, TEST_SHAPES, Shape
from scripts.tuning.env import ACTIONS, DEFAULT_START, STOP, TuningEnv, apply
from scripts.tuning.session import BudgetExhausted, Session
from scripts.tuning.table import ROOT, Config, expected_configs, load_table

PILOT = ROOT / "data" / "pilot"
TABLE = load_table(PILOT)
DECODE = Shape(1, 4096, 1024)


def read_rows(shape):
    with open(PILOT / f"M{shape.M}_N{shape.N}_K{shape.K}.csv", newline="") as f:
        return list(csv.DictReader(f))


def config_of(row):
    return Config(*(int(row[k]) for k in Config._fields))


def write_rows(path, rows, shape=None):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow(r if shape is None else {**r, "M": shape.M, "N": shape.N, "K": shape.K})


class TestTable(unittest.TestCase):
    def test_rows_are_valid_configs(self):
        self.assertEqual(set(TABLE.configs()), expected_configs())
        self.assertEqual(len(TABLE.configs()), 21984)
        self.assertEqual(TABLE.shapes(), sorted(PILOT_SHAPES))
        self.assertNotIn("ncu_duration_us", TABLE.counter_names)

    def test_lookup_matches_csv(self):
        rows = read_rows(DECODE)
        for r in rows[::5000]:
            m = TABLE.lookup(DECODE, config_of(r))
            self.assertEqual(m.gflops, float(r["gflops"]))
            self.assertEqual(m.ms_median, float(r["ms_median"]))
            self.assertEqual(m.counters["ncu_sm_pct"], float(r["ncu_sm_pct"]))
            # normalized counters (TUNING_SPEC.md, "Counters in the state")
            self.assertAlmostEqual(m.counters["ncu_smem_bank_conflicts"],
                                   float(r["ncu_smem_bank_conflicts"]) / (2 * 1 * 4096 * 1024))
            self.assertAlmostEqual(m.counters["ncu_l1_to_l2_sectors"],
                                   float(r["ncu_l1_to_l2_sectors"]) * 32 / (4 * (1024 + 1024 * 4096 + 4096)))

    def test_best_is_max(self):
        for shape in PILOT_SHAPES:
            best = max(read_rows(shape), key=lambda r: float(r["gflops"]))
            self.assertEqual(TABLE.best(shape), config_of(best))
            self.assertEqual(TABLE.best_gflops(shape), float(best["gflops"]))

    def test_test_shapes_skipped_unless_allowed(self):
        test_shape = Shape(1, 768, 768)
        self.assertIn(test_shape, TEST_SHAPES)
        with tempfile.TemporaryDirectory() as d:
            shutil.copy(PILOT / f"M1_N4096_K1024.csv", d)
            write_rows(Path(d) / "M1_N768_K768.csv", read_rows(DECODE), shape=test_shape)
            t = load_table(d)
            self.assertEqual(t.shapes(), [DECODE])
            self.assertEqual(t.skipped_test_shapes, [test_shape])
            self.assertIn(test_shape, load_table(d, allow_test=True).shapes())

    def test_incomplete_table_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            write_rows(Path(d) / "M1_N4096_K1024.csv", read_rows(DECODE)[:-1])
            with self.assertRaisesRegex(ValueError, "1 of 21984 rows missing"):
                load_table(d)

    def test_empty_value_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            rows = read_rows(DECODE)
            rows[3]["ncu_sm_pct"] = ""
            write_rows(Path(d) / "M1_N4096_K1024.csv", rows)
            with self.assertRaisesRegex(ValueError, "line 5: empty or non-numeric"):
                load_table(d)

    def test_row_for_wrong_shape_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            write_rows(Path(d) / "M1_N4096_K1024.csv", read_rows(DECODE), shape=Shape(1, 4096, 2048))
            with self.assertRaisesRegex(ValueError, "row for shape"):
                load_table(d)


class TestSession(unittest.TestCase):
    def test_cache_hits_are_free(self):
        s = Session(TABLE, DECODE, budget=5)
        m1, new1 = s.measure(DEFAULT_START)
        m2, new2 = s.measure(DEFAULT_START)
        self.assertTrue(new1)
        self.assertFalse(new2)
        self.assertIs(m1, m2)
        self.assertEqual(s.used, 1)

    def test_budget(self):
        s = Session(TABLE, DECODE, budget=2)
        configs = TABLE.configs()
        s.measure(configs[0])
        s.measure(configs[1])
        self.assertTrue(s.exhausted)
        s.measure(configs[0])  # cached: still fine
        with self.assertRaises(BudgetExhausted):
            s.measure(configs[2])

    def test_metrics(self):
        s = Session(TABLE, DECODE, budget=3)
        s.measure(DEFAULT_START)
        s.measure(TABLE.best(DECODE))
        start_frac = TABLE.lookup(DECODE, DEFAULT_START).gflops / TABLE.best_gflops(DECODE)
        self.assertAlmostEqual(s.fraction_of_best(after=1), start_frac)
        self.assertEqual(s.fraction_of_best(), 1.0)
        self.assertEqual(s.fraction_of_best(after=50), 1.0)  # stopped early: keeps final best
        self.assertEqual(s.measurements_to(0.9), 2)
        self.assertEqual(s.measurements_to(start_frac), 1)
        self.assertEqual(s.best_config, TABLE.best(DECODE))

    def test_never_reached(self):
        s = Session(TABLE, DECODE, budget=3)
        s.measure(DEFAULT_START)
        self.assertIsNone(s.measurements_to(0.9))


class TestEnv(unittest.TestCase):
    def test_observation_sizes(self):
        for counters, size in [(False, 25), (True, 31)]:
            env = TuningEnv(TABLE, counters=counters, seed=0)
            obs, info = env.reset()
            self.assertEqual(len(obs), size)
            self.assertEqual(env.observation_size, size)
            self.assertEqual(info["used"], 1)  # the start config is measured
            self.assertTrue(all(math.isfinite(x) for x in obs))

    def test_neighbor_bits(self):
        env = TuningEnv(TABLE, counters=False, neighbor_bits=True, seed=0)
        obs, _ = env.reset(shape=DECODE)
        names = env.observation_names()
        self.assertEqual((len(obs), env.observation_size), (25 + 16, 25 + 16))
        self.assertEqual(names[25:27], ["seen_BM+", "seen_BM-"])
        self.assertEqual(names[-1], "seen_PAD_toggle")
        self.assertEqual(obs[25:], [0.0] * 16)  # only the start config is measured
        up, down = ACTIONS.index(("SPLITK", +1)), ACTIONS.index(("SPLITK", -1))
        bit = lambda obs, a: obs[25 + a]
        obs, *_ = env.step(up)  # SPLITK 1 -> 2: stepping back down leads to the measured start
        self.assertEqual(bit(obs, down), 1.0)
        self.assertEqual(sum(obs[25:]), 1.0)
        obs, *_ = env.step(down)  # back at the start (cache hit): SPLITK+ now leads to a measured config
        self.assertEqual(bit(obs, up), 1.0)
        self.assertEqual(sum(obs[25:]), 1.0)
        # 0 past the end of a value list; the first 25 values are those of the plain state
        env.reset(shape=DECODE, start=DEFAULT_START._replace(SPLITK=8))
        obs = env._observation()
        self.assertEqual(bit(obs, up), 0.0)
        self.assertEqual(obs[:25], TuningEnv(TABLE, counters=False, seed=0).reset(
            shape=DECODE, start=DEFAULT_START._replace(SPLITK=8))[0])
        # along a random walk, each bit says whether its move leads to a config measured so far
        rng = random.Random(0)
        obs, _ = env.reset(shape=DECODE)
        for _ in range(40):
            measured = set(env.session.trace)
            self.assertEqual(obs[25:], [float(apply(env.config, a) in measured) for a in range(STOP)])
            a = rng.choice([a for a, ok in enumerate(env.action_mask()) if ok and a != STOP])
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc:
                break

    def test_observations_roughly_in_unit_range(self):
        env = TuningEnv(TABLE, seed=0)
        for shape in TABLE.shapes():
            for config in TABLE.configs()[::997]:
                env.reset(shape=shape, start=config)
                obs = env._observation()
                for name, x in zip(env.observation_names(), obs):
                    self.assertTrue(-0.2 <= x <= 1.2, f"{name}={x} for {shape} {config}")

    def test_mask_matches_table(self):
        env = TuningEnv(TABLE, seed=0)
        for config in TABLE.configs()[::500]:
            env.reset(shape=DECODE, start=config)
            mask = env.action_mask()
            self.assertTrue(mask[STOP])
            for a in range(STOP):
                nxt = apply(config, a)
                self.assertEqual(mask[a], nxt is not None and TABLE.has(nxt))

    def test_edge_of_value_list_masked(self):
        env = TuningEnv(TABLE, seed=0)
        env.reset(shape=DECODE, start=DEFAULT_START._replace(SPLITK=8))
        self.assertFalse(env.action_mask()[ACTIONS.index(("SPLITK", +1))])
        with self.assertRaises(ValueError):
            env.step(ACTIONS.index(("SPLITK", +1)))

    def test_reward_and_cache(self):
        env = TuningEnv(TABLE, lam=0.01, seed=0)
        env.reset(shape=DECODE)
        up, down = ACTIONS.index(("SPLITK", +1)), ACTIONS.index(("SPLITK", -1))
        start = TABLE.lookup(DECODE, DEFAULT_START).gflops
        new = TABLE.lookup(DECODE, DEFAULT_START._replace(SPLITK=2)).gflops
        _, r, term, trunc, info = env.step(up)
        self.assertTrue(info["measured"])
        self.assertAlmostEqual(r, math.log(max(start, new)) - math.log(start) - 0.01)
        _, r, term, trunc, info = env.step(down)  # back to the start config: cached
        self.assertFalse(info["measured"])
        self.assertEqual(r, 0.0)
        self.assertEqual(info["used"], 2)
        self.assertFalse(term or trunc)

    def test_budget_ends_episode(self):
        env = TuningEnv(TABLE, budget=5, seed=0)
        rng = random.Random(0)
        env.reset()
        done, total = False, 0.0
        while not done:
            a = rng.choice([a for a, ok in enumerate(env.action_mask()) if ok and a != STOP])
            _, r, term, trunc, info = env.step(a)
            total += r
            done = term or trunc
        self.assertTrue(term)
        self.assertEqual(info["used"], 5)
        # rewards telescope: total = log(final best / start) - lam per measurement after the start
        start = TABLE.lookup(env.session.shape, DEFAULT_START).gflops
        self.assertAlmostEqual(total, math.log(info["best_gflops"] / start) - 0.01 * 4)
        with self.assertRaises(RuntimeError):
            env.step(STOP)

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            TuningEnv(TABLE, budget=1)
        bad = Config(BM=16, BN=32, BK=8, TM=8, TN=8, VEC=0, STAGES=1, SPLITK=1, PAD=0)  # 8 threads
        self.assertFalse(TABLE.has(bad))
        with self.assertRaises(ValueError):
            TuningEnv(TABLE, start=bad)
        with self.assertRaises(ValueError):
            TuningEnv(TABLE).reset(start=bad)

    def test_stop(self):
        env = TuningEnv(TABLE, seed=0)
        env.reset()
        _, r, term, trunc, info = env.step(STOP)
        self.assertEqual((r, term, trunc), (0.0, True, False))

    def test_cache_loop_truncated(self):
        env = TuningEnv(TABLE, budget=50, max_steps=10, seed=0)
        env.reset(shape=DECODE)
        up, down = ACTIONS.index(("SPLITK", +1)), ACTIONS.index(("SPLITK", -1))
        for i in range(10):
            _, _, term, trunc, info = env.step(up if i % 2 == 0 else down)
        self.assertEqual((term, trunc), (False, True))
        self.assertEqual(info["used"], 2)

    def test_seeded_shapes_repeat(self):
        a, b = TuningEnv(TABLE, seed=1), TuningEnv(TABLE, seed=1)
        self.assertEqual([a.reset()[1]["shape"] for _ in range(10)],
                         [b.reset()[1]["shape"] for _ in range(10)])


if __name__ == "__main__":
    unittest.main()
