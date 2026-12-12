"""Tests for train_ppo.py and launch.py's run plan, on the pilot table.

  uv run python -m scripts.ppo.test_train_ppo
"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from scripts.common.seeds import FINAL_SEEDS, TUNING_SEEDS
from scripts.common.shapes import TRAIN_SHAPES, TUNE_TRAIN_SHAPES, VAL_SHAPES
from scripts.ppo import launch
from scripts.ppo.train_ppo import main

DECODE, PREFILL_A, PREFILL_B = "1x4096x1024", "512x4096x1024", "512x1024x4096"


def quiet(f, *args):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return f(list(args))


def error_of(*args):
    """Runs main expecting an argparse error; returns the message."""
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
        with unittest.TestCase().assertRaises(SystemExit):
            main(list(args))
    return err.getvalue()


class TestTrainPPO(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "run"

    def tearDown(self):
        self.tmp.cleanup()

    def test_run(self):
        out = quiet(main, "--timesteps", "4096", "--eval-every", "2048", "--net-arch", "32", "16",
                    "--lam", "0.003", "--no-counters", "--train-shapes", DECODE, PREFILL_A,
                    "--eval-shapes", PREFILL_B, "--out", str(self.out))
        self.assertTrue((out / "model.zip").exists())
        self.assertTrue(any((out / "tb").glob("events.out.tfevents.*")))
        r = json.loads((out / "results.json").read_text())
        self.assertEqual(r["setting"], {"counters": False, "lam": 0.003, "net_arch": [32, 16], "timesteps": 4096})
        self.assertEqual(r["hyperparameters"]["net_arch"], [32, 16])  # separate pi and vf networks
        self.assertEqual(r["hyperparameters"]["gamma"], 0.99)
        self.assertEqual(r["options"]["train_shapes"], [DECODE, PREFILL_A])
        commit = r["provenance"]["git_commit"]
        self.assertTrue(commit is None or len(commit) == 40)  # None outside a git checkout, e.g. from a zip
        self.assertEqual([p["timesteps"] for p in r["curve"]], [2048, 4096])
        (rec,) = r["runs"]  # one deterministic run per eval shape, in the shared format
        self.assertEqual((rec["shape"], rec["seed"]), (PREFILL_B, 0))
        self.assertEqual(rec["configs"][0], "64x64x8 4x4 v0 p0 st1 s1")
        self.assertEqual(len(rec["history"]), len(rec["configs"]))
        self.assertAlmostEqual(r["score"], r["curve"][-1]["score"])  # same final policy

    def test_neighbor_bits(self):
        out = quiet(main, "--timesteps", "128", "--net-arch", "8", "--lam", "0.003", "--no-counters",
                    "--neighbor-bits", "--train-shapes", DECODE, "--eval-shapes", PREFILL_B, "--out", str(self.out))
        r = json.loads((out / "results.json").read_text())
        self.assertEqual(r["setting"], {"counters": False, "lam": 0.003, "net_arch": [8], "timesteps": 128,
                                        "neighbor_bits": True})
        self.assertEqual(len(r["runs"]), 1)

    def test_hybrid(self):
        # the full table: each training shape ranks on the other training shapes with its M
        train = ["1x1536x512", "512x1536x512", "1x3840x1280", "512x3840x1280"]
        out = quiet(main, "--table", "full", "--timesteps", "128", "--net-arch", "8", "--lam", "0.003",
                    "--no-counters", "--neighbor-bits", "--hybrid", "--train-shapes", *train,
                    "--eval-shapes", "1x3072x1024", "--out", str(self.out))
        r = json.loads((out / "results.json").read_text())
        self.assertEqual(r["setting"], {"counters": False, "lam": 0.003, "net_arch": [8], "timesteps": 128,
                                        "neighbor_bits": True, "hybrid": True})
        self.assertEqual(r["runs"][0]["configs"][0], "64x64x8 4x4 v0 p0 st1 s1")
        base = ["--timesteps", "64", "--out", str(self.out / "x")]
        self.assertIn("--hybrid needs", error_of(*base, "--no-counters", "--hybrid"))
        self.assertIn("--hybrid needs", error_of(*base, "--neighbor-bits", "--hybrid"))
        # the pilot table has one decode shape: no other training shape to rank it on
        self.assertIn("--hybrid: no other training shape", error_of(*base, "--no-counters", "--neighbor-bits", "--hybrid"))

    def test_no_eval_shapes(self):
        out = quiet(main, "--timesteps", "64", "--eval-shapes", "--train-shapes", DECODE, "--out", str(self.out))
        r = json.loads((out / "results.json").read_text())
        self.assertEqual(r["runs"], [])
        self.assertNotIn("score", r)

    def test_errors_before_training(self):
        out = ["--timesteps", "64", "--out", str(self.out)]
        self.assertIn("not in data/pilot", error_of(*out, "--train-shapes", "1x2x3"))
        self.assertIn("held-out test shape", error_of(*out, "--eval-shapes", "1x768x768"))
        self.assertIn("expected MxNxK", error_of(*out, "--train-shapes", "decode"))
        self.assertIn("needs eval shapes", error_of(*out, "--eval-shapes", "--eval-every", "10"))
        self.assertFalse(self.out.exists())
        quiet(main, *out, "--eval-shapes", DECODE)
        self.assertIn("already has results.json", error_of(*out))


def values(argv, flag):
    rest = argv[argv.index(flag) + 1:]
    return rest[:next((i for i, a in enumerate(rest) if a.startswith("--")), len(rest))]


class TestLaunchPlan(unittest.TestCase):
    def plan(self, *argv):
        return launch.plan(launch.parse_args(list(argv)))

    def test_grid(self):
        runs = self.plan("grid", "--timesteps", "1000")
        self.assertEqual(len(runs), 5 * 2 * 2 * len(TUNING_SEEDS))  # λ × network × condition × seed
        self.assertEqual(len({out for out, _ in runs}), len(runs))
        out, argv = runs[0]  # larger networks first
        self.assertEqual(out.relative_to(launch.ROOT).parts[-3:], ("grid", "counters-lam0-net256x256-t1000", "s100"))
        self.assertEqual(values(argv, "--train-shapes"), list(map(str, TUNE_TRAIN_SHAPES)))
        self.assertEqual(values(argv, "--eval-shapes"), list(map(str, VAL_SHAPES)))
        self.assertEqual(values(argv, "--eval-every"), ["100000"])

    def test_curve(self):
        runs = self.plan("curve", "--timesteps", "1000", "--counters", "on")
        self.assertEqual(len(runs), len(TUNING_SEEDS))
        self.assertEqual((values(runs[0][1], "--lam"), values(runs[0][1], "--net-arch")), (["0.01"], ["64", "64"]))

    def test_final(self):
        runs = self.plan("final", "--timesteps", "1000", "--counters", "off", "--lam", "0.003", "--net-arch", "256", "256")
        self.assertEqual(len(runs), len(FINAL_SEEDS))
        out, argv = runs[0]
        self.assertEqual(out.parent.name, "nocounters-lam0.003-net256x256-t1000")
        self.assertEqual(values(argv, "--train-shapes"), list(map(str, TRAIN_SHAPES)))
        self.assertEqual(values(argv, "--eval-shapes"), [])
        self.assertNotIn("--eval-every", argv)

    def test_neighbor_bits(self):
        runs = self.plan("grid", "--timesteps", "1000", "--counters", "off", "--neighbor-bits")
        self.assertEqual(len(runs), 5 * 2 * len(TUNING_SEEDS))  # λ × network × seed, counters off only
        out, argv = runs[0]
        self.assertEqual(out.relative_to(launch.ROOT).parts[-3:], ("grid", "nocounters-bits-lam0-net256x256-t1000", "s100"))
        self.assertIn("--neighbor-bits", argv)
        self.assertNotIn("--neighbor-bits", self.plan("grid", "--timesteps", "1000")[0][1])
        out, _ = self.plan("final", "--timesteps", "1000", "--counters", "off", "--neighbor-bits",
                           "--lam", "0.003", "--net-arch", "64", "64")[0]
        self.assertEqual(out.parent.name, "nocounters-bits-lam0.003-net64x64-t1000")

    def test_hybrid(self):
        runs = self.plan("grid", "--timesteps", "1000", "--counters", "off", "--hybrid")
        self.assertEqual(len(runs), 5 * 2 * len(TUNING_SEEDS))
        out, argv = runs[0]
        self.assertEqual(out.parent.name, "nocounters-bits-hybrid-lam0-net256x256-t1000")
        self.assertIn("--neighbor-bits", argv)
        self.assertIn("--hybrid", argv)

    def test_methods(self):
        from scripts.ppo.collect import method
        m = lambda **setting: method([{"setting": {"counters": False} | setting}])
        self.assertEqual((m(), m(counters=True), m(neighbor_bits=True), m(neighbor_bits=True, hybrid=True)),
                         ("ppo_no_counters", "ppo_counters", "ppo_neighbor_bits", "ppo_hybrid"))

    def test_bad_arguments(self):
        for argv in (["final", "--timesteps", "1"],
                     ["grid", "--timesteps", "1", "--hybrid"],  # needs counters off
                     ["grid", "--timesteps", "1", "--neighbor-bits"],  # needs counters off
                     ["grid", "--timesteps", "1", "--counters", "on", "--neighbor-bits"],
                     ["final", "--timesteps", "1", "--lam", "0", "--net-arch", "64"],  # counters both
                     ["grid", "--timesteps", "1", "--lam", "0.01"]):
            with self.subTest(argv=argv), self.assertRaises(SystemExit):
                quiet(launch.parse_args, *argv)


if __name__ == "__main__":
    unittest.main()
