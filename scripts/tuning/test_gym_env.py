"""Tests for the gymnasium wrapper, on the pilot table.

  uv run python -m scripts.tuning.test_gym_env
"""

import unittest

import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks, is_masking_supported
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.env_util import make_vec_env

from scripts.common.shapes import Shape
from scripts.tuning.env import STOP
from scripts.tuning.gym_env import GymTuningEnv
from scripts.tuning.table import load_table

TABLE = load_table("data/pilot")
DECODE = Shape(1, 4096, 1024)


class MaskedToStop(GymTuningEnv):
    """check_env sends random actions without masks; turn masked ones into STOP."""

    def step(self, action):
        return super().step(action if self.action_masks()[action] else STOP)


class TestGymEnv(unittest.TestCase):
    def test_check_env(self):
        for counters in (False, True):
            check_env(MaskedToStop(TABLE, counters=counters, seed=0), warn=True, skip_render_check=True)

    def test_spaces_and_dtypes(self):
        env = GymTuningEnv(TABLE, counters=True, seed=0)
        obs, info = env.reset(seed=0)
        self.assertEqual(obs.dtype, np.float32)
        self.assertEqual(obs.shape, (31,))
        self.assertIn(obs, env.observation_space)
        mask = env.action_masks()
        self.assertEqual((mask.dtype, mask.shape), (np.dtype(bool), (17,)))
        self.assertTrue(mask[STOP])

    def test_random_masked_episodes(self):
        env = GymTuningEnv(TABLE, budget=20, seed=0)
        rng = np.random.default_rng(0)
        for episode in range(20):
            env.reset(seed=episode)
            done = False
            while not done:
                valid = np.flatnonzero(env.action_masks()[:STOP])  # never STOP: run to the end
                obs, reward, terminated, truncated, info = env.step(rng.choice(valid))
                self.assertIn(obs, env.observation_space)
                done = terminated or truncated
            self.assertLessEqual(info["used"], 20)
            self.assertTrue(terminated or env.inner.steps == env.inner.max_steps)

    def test_options_pick_shape(self):
        env = GymTuningEnv(TABLE, seed=0)
        _, info = env.reset(options={"shape": DECODE})
        self.assertEqual(info["shape"], DECODE)

    def test_lam_passes_through(self):
        env = GymTuningEnv(TABLE, lam=0.01)
        env.lam = 0.05
        self.assertEqual(env.inner.lam, 0.05)

    def test_masks_reach_maskable_ppo(self):
        vec = make_vec_env(lambda: GymTuningEnv(TABLE, budget=10), n_envs=2, seed=0)
        self.assertTrue(is_masking_supported(vec))
        vec.reset()
        self.assertEqual(get_action_masks(vec).shape, (2, 17))
        # a short run: MaskablePPO raises if it ever steps a masked action
        MaskablePPO("MlpPolicy", vec, n_steps=64, batch_size=32, seed=0, device="cpu").learn(256)


if __name__ == "__main__":
    unittest.main()
