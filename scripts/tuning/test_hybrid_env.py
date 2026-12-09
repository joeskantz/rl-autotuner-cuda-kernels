"""Tests for the portfolio-jump hybrid env (env tests on the pilot table with hand-made rankings,
ranking tests on the full table).

  uv run python -m scripts.tuning.test_hybrid_env
"""

import math
import random
import unittest

import numpy as np
from sb3_contrib import MaskablePPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.env_util import make_vec_env

from scripts.baselines.portfolio import build_rankings
from scripts.common.shapes import PILOT_SHAPES, TEST_SHAPES, TRAIN_SHAPES, TUNE_TRAIN_SHAPES, VAL_SHAPES, Shape
from scripts.tuning.env import ACTIONS, DEFAULT_START, STOP, TuningEnv
from scripts.tuning.gym_env import GymTuningEnv
from scripts.tuning.hybrid_env import JUMP, HybridTuningEnv, shape_rankings
from scripts.tuning.table import load_table

PILOT = load_table("data/pilot")
DECODE = Shape(1, 4096, 1024)
SPLITK_UP = ACTIONS.index(("SPLITK", +1))
NEAR = DEFAULT_START._replace(SPLITK=2)                  # one SPLITK+ move from the start
FAR = [c for c in PILOT.configs()[::2000] if c not in (DEFAULT_START, NEAR)][:5]
RANKINGS = {s: [NEAR] + FAR for s in PILOT_SHAPES}      # hand-made: NEAR, then 5 others


def env(**kwargs):
    return HybridTuningEnv(PILOT, RANKINGS, seed=0, **kwargs)


class TestRankings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full = load_table("data/full", allow_test=True)

    def test_training_shapes_leave_themselves_out(self):
        r = shape_rankings(self.full, TUNE_TRAIN_SHAPES, TUNE_TRAIN_SHAPES + VAL_SHAPES)
        for s in TUNE_TRAIN_SHAPES:
            self.assertEqual(r[s], build_rankings(self.full, [t for t in TUNE_TRAIN_SHAPES if t != s])[s.M])
            self.assertNotEqual(r[s], build_rankings(self.full, TUNE_TRAIN_SHAPES)[s.M])
        for s in VAL_SHAPES:  # not a training shape: ranked on all of them, as the portfolio baseline
            self.assertEqual(r[s], build_rankings(self.full, TUNE_TRAIN_SHAPES)[s.M])
        self.assertNotIn(DEFAULT_START, r[VAL_SHAPES[0]])

    def test_final_rankings(self):
        r = shape_rankings(self.full, TRAIN_SHAPES, TEST_SHAPES)
        self.assertEqual(r[TEST_SHAPES[0]], build_rankings(self.full, TRAIN_SHAPES)[TEST_SHAPES[0].M])
        s = TRAIN_SHAPES[0]
        r = shape_rankings(self.full, TRAIN_SHAPES, [s])
        self.assertEqual(r[s], build_rankings(self.full, TRAIN_SHAPES[1:])[s.M])

    def test_no_other_shape_with_the_same_m_rejected(self):
        decode = Shape(1, 4096, 1024)  # the only decode shape among the pilot shapes
        with self.assertRaises(ValueError):
            shape_rankings(PILOT, PILOT_SHAPES, PILOT_SHAPES)
        self.assertEqual(len(shape_rankings(PILOT, PILOT_SHAPES, [s for s in PILOT_SHAPES if s != decode])), 2)


class TestHybridEnv(unittest.TestCase):
    def test_spaces(self):
        e = env()
        obs, info = e.reset(shape=DECODE)
        plain = TuningEnv(PILOT, counters=False, neighbor_bits=True, seed=0).reset(shape=DECODE)[0]
        self.assertEqual(obs, plain + [0.0])  # the neighbor-bits state plus jump_rank
        self.assertEqual((e.num_actions, JUMP, len(e.action_mask())), (18, 17, 18))
        self.assertEqual(e.observation_names()[-1], "jump_rank")
        self.assertTrue(e.action_mask()[JUMP])
        self.assertEqual(info["used"], 1)

    def test_jump_measures_next_candidate(self):
        e = env(lam=0.01)
        e.reset(shape=DECODE)
        start = PILOT.lookup(DECODE, DEFAULT_START).gflops
        near = PILOT.lookup(DECODE, NEAR).gflops
        obs, r, term, trunc, info = e.step(JUMP)
        self.assertEqual((info["config"], info["measured"], info["used"]), (NEAR, True, 2))
        self.assertAlmostEqual(r, math.log(max(start, near)) - math.log(start) - 0.01)
        self.assertEqual(obs[-1], 1 / 50)
        self.assertEqual(e.config, NEAR)  # local moves continue from the jumped-to config
        self.assertEqual(obs[25 + ACTIONS.index(("SPLITK", -1))], 1.0)  # the start is one move back
        _, _, _, _, info = e.step(JUMP)
        self.assertEqual(info["config"], FAR[0])
        self.assertFalse(term or trunc)

    def test_candidate_measured_by_local_move_is_skipped(self):
        e = env()
        e.reset(shape=DECODE)
        e.step(SPLITK_UP)  # measures NEAR, the top candidate
        self.assertEqual(e._observation()[-1], 1 / 50)
        _, r, _, _, info = e.step(JUMP)
        self.assertEqual((info["config"], info["used"]), (FAR[0], 3))  # a jump always measures

    def test_ranking_runs_out(self):
        e = env()
        e.reset(shape=DECODE)
        for _ in range(len(RANKINGS[DECODE])):
            e.step(JUMP)
        self.assertFalse(e.action_mask()[JUMP])
        with self.assertRaises(ValueError):
            e.step(JUMP)
        self.assertTrue(e.action_mask()[STOP])

    def test_budget_ends_episode_and_rewards_telescope(self):
        e = HybridTuningEnv(PILOT, RANKINGS, budget=6, lam=0.01, seed=0)
        rng = random.Random(0)
        for episode in range(10):
            e.reset()
            total, done = 0.0, False
            while not done:
                a = rng.choice([a for a, ok in enumerate(e.action_mask()) if ok and a != STOP])
                _, r, term, trunc, info = e.step(a)
                total += r
                done = term or trunc
            start = PILOT.lookup(e.session.shape, DEFAULT_START).gflops
            self.assertAlmostEqual(total, math.log(info["best_gflops"] / start) - 0.01 * (info["used"] - 1))
            self.assertLessEqual(info["used"], 6)
            with self.assertRaises(RuntimeError):
                e.step(JUMP)

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            HybridTuningEnv(PILOT, RANKINGS, counters=True)
        with self.assertRaises(ValueError):
            HybridTuningEnv(PILOT, RANKINGS, neighbor_bits=False)
        with self.assertRaises(ValueError):  # a shape without a ranking
            HybridTuningEnv(PILOT, {DECODE: FAR})

    def test_gym_and_maskable_ppo(self):
        class MaskedToStop(GymTuningEnv):
            def step(self, action):
                return super().step(action if self.action_masks()[action] else STOP)

        check_env(MaskedToStop(PILOT, rankings=RANKINGS, counters=False, neighbor_bits=True, seed=0),
                  warn=True, skip_render_check=True)
        g = GymTuningEnv(PILOT, rankings=RANKINGS, counters=False, neighbor_bits=True)
        self.assertEqual((g.observation_space.shape, g.action_space.n), ((42,), 18))
        self.assertEqual(g.reset(seed=0)[0].dtype, np.float32)
        vec = make_vec_env(lambda: GymTuningEnv(PILOT, rankings=RANKINGS, counters=False, neighbor_bits=True,
                                                budget=10), n_envs=2, seed=0)
        # MaskablePPO raises if it ever steps a masked action
        MaskablePPO("MlpPolicy", vec, n_steps=64, batch_size=32, seed=0, device="cpu").learn(256)


if __name__ == "__main__":
    unittest.main()
