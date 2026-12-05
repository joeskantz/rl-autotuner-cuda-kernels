"""Tests for train_ppo.py, on the pilot table (each run trains one 2,048-step rollout).

  uv run python -m scripts.ppo.test_train_ppo
"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from scripts.ppo.train_ppo import main

DECODE, PREFILL_A, PREFILL_B = "1x4096x1024", "512x4096x1024", "512x1024x4096"
QUICK = ["--timesteps", "64", "--eval-episodes", "1"]


def run(*args):
    """Runs main quietly; returns its output folder."""
    with contextlib.redirect_stdout(io.StringIO()):
        return main(list(args))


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

    def test_held_out_shape_and_record(self):
        out = run(*QUICK, "--no-reference", "--train-shapes", DECODE, PREFILL_A,
                  "--eval-shapes", PREFILL_B, DECODE, "--out", str(self.out))
        self.assertTrue((out / "model.zip").exists())
        r = json.loads((out / "results.json").read_text())
        self.assertEqual({s: v["role"] for s, v in r["shapes"].items()}, {PREFILL_B: "held out", DECODE: "train"})
        self.assertEqual(set(r["shapes"][DECODE]["methods"]), {"ppo determ.", "ppo sampled"})
        o = r["options"]
        self.assertIs(o["counters"], True)          # real values, not strings
        self.assertEqual(o["seed"], 0)
        self.assertEqual(o["train_shapes"], [DECODE, PREFILL_A])
        self.assertEqual(r["hyperparameters"]["gamma"], 0.99)
        self.assertEqual(r["hyperparameters"]["clip_range"], 0.2)
        self.assertEqual(r["training"]["timesteps_trained"], 2048)  # one whole rollout
        self.assertEqual(len(r["provenance"]["git_commit"]), 40)
        self.assertIn("torch", r["provenance"]["packages"])
        self.assertTrue(r["provenance"]["os"])
        self.assertIsNotNone(r["table"]["git_commit"])

    def test_reference_on_by_default(self):
        out = run(*QUICK, "--eval-shapes", DECODE, "--out", str(self.out))
        methods = json.loads((out / "results.json").read_text())["shapes"][DECODE]["methods"]
        self.assertEqual(methods["random search"]["runs"], 2000)

    def test_refuses_to_overwrite(self):
        args = [*QUICK, "--no-reference", "--eval-shapes", DECODE, "--out", str(self.out)]
        run(*args)
        self.assertIn("already has results.json", error_of(*args))
        run(*args, "--force")

    def test_bad_shapes_fail_before_training(self):
        self.assertIn("not in data/pilot", error_of(*QUICK, "--train-shapes", "1x2x3", "--out", str(self.out)))
        self.assertIn("held-out test shape", error_of(*QUICK, "--eval-shapes", "1x768x768", "--out", str(self.out)))
        self.assertIn("expected MxNxK", error_of(*QUICK, "--train-shapes", "decode", "--out", str(self.out)))
        self.assertFalse(self.out.exists())  # nothing written


if __name__ == "__main__":
    unittest.main()
