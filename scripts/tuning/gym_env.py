"""gymnasium.Env wrapper around TuningEnv, for stable-baselines3 / sb3-contrib.

  env = GymTuningEnv(load_table("data/pilot"), budget=50, counters=True)
  obs, info = env.reset(seed=0)                       # or options={"shape": ..., "start": ...}
  obs, reward, terminated, truncated, info = env.step(action)
  env.action_masks()                                  # MaskablePPO looks for this exact name

TuningEnv does the work (see env.py); this only converts observations to float32 numpy
arrays and declares the spaces. A masked action raises ValueError, as in TuningEnv:
MaskablePPO never picks one.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from scripts.tuning.env import TuningEnv
from scripts.tuning.hybrid_env import HybridTuningEnv


class GymTuningEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, table, rankings=None, **kwargs):
        """kwargs go to TuningEnv: budget, counters, lam, shapes, start, max_steps, seed,
        neighbor_bits. With rankings ({shape: candidates}), the env is the portfolio-jump
        hybrid (hybrid_env.py)."""
        self.inner = TuningEnv(table, **kwargs) if rankings is None else HybridTuningEnv(table, rankings, **kwargs)
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.inner.observation_size,), np.float32)
        self.action_space = spaces.Discrete(self.inner.num_actions)

    @property
    def lam(self):
        return self.inner.lam

    @lam.setter
    def lam(self, value):
        """Measurement cost; a training callback can lower it between episodes."""
        self.inner.lam = value

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        obs, info = self.inner.reset(shape=options.get("shape"), start=options.get("start"), seed=seed)
        return np.asarray(obs, dtype=np.float32), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.inner.step(int(action))
        return np.asarray(obs, dtype=np.float32), float(reward), terminated, truncated, info

    def action_masks(self):
        return np.asarray(self.inner.action_mask(), dtype=bool)
