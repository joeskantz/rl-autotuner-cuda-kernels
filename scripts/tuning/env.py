"""RL environment for tuning one GEMM shape within a measurement budget.

The API follows gymnasium (reset / step returning terminated and truncated) without
depending on it, so a gymnasium.Env wrapper is a thin layer:

  env = TuningEnv(load_table("data/pilot"), budget=50, counters=True)
  obs, info = env.reset(seed=0)
  obs, reward, terminated, truncated, info = env.step(action)   # action allowed by env.action_mask()

Episode: a shape is drawn from the table's shapes (or given to reset), the start config is
measured (this uses the first measurement of the budget, for every method alike), and each
step moves one parameter.

Actions (ACTIONS): one step up or down the value list of BM, BN, BK, TM, TN, STAGES or
SPLITK (14), toggle VEC or PAD (2), STOP. A move is allowed only if the config it leads to
has a row in the table (TUNING_SPEC.md, "Action masking"); STOP is always allowed.

Reward: log(best after) - log(best before) - lam for a new measurement. Moving to a config
already measured is served from the cache: no measurement is used and the reward is 0.
info["measured"] says which happened (the proposal does not discount cache-hit steps).

The episode ends (terminated) on STOP or once the budget is used. Cache hits cost nothing,
so an agent could move between measured configs forever: the episode is truncated after
max_steps steps (default 4 x budget).

Observation (a list of floats; layout in observation_names()), each scaled to roughly [0, 1]:
  shape:            log2 M, N, K / 16
  intensity:        log2(FLOPs / minimum bytes) / 10
  config:           each parameter's index in its value list / (number of values - 1)
  best config:      the same, for the best config measured so far
  gflops:           log2 GFLOP/s / 16, of the current config and of the best so far
  remaining:        measurements left / budget
  counters:         (counters=True only) the current config's ncu counters, see counter_feature
  neighbor bits:    (neighbor_bits=True only) for each move action (the 16 before STOP), 1 if the
                    config it leads to was already measured this episode (a free cache hit), else 0
"""

import math
import random

from scripts.tuning.session import Session
from scripts.tuning.table import PARAM_VALUES, Config, flops, min_bytes

STEP_PARAMS = ("BM", "BN", "BK", "TM", "TN", "STAGES", "SPLITK")
TOGGLE_PARAMS = ("VEC", "PAD")
# (parameter, step): step is +1 / -1 along the value list, 0 = toggle; (None, 0) = STOP
ACTIONS = ([(p, d) for p in STEP_PARAMS for d in (+1, -1)]
           + [(p, 0) for p in TOGGLE_PARAMS]
           + [(None, 0)])
STOP = len(ACTIONS) - 1

# A classic SGEMM tiling: 64x64 block tile, 4x4 per thread, no extras
DEFAULT_START = Config(BM=64, BN=64, BK=8, TM=4, TN=4, VEC=0, STAGES=1, SPLITK=1, PAD=0)

_INDEX = {p: {v: i for i, v in enumerate(vals)} for p, vals in PARAM_VALUES.items()}


def action_name(a):
    p, d = ACTIONS[a]
    return "STOP" if p is None else f"{p}{'+' if d > 0 else '-' if d < 0 else ' toggle'}"


def apply(config, action):
    """The config an action leads to, or None if it steps past the end of a value list
    (STOP returns the config unchanged)."""
    p, d = ACTIONS[action]
    if p is None:
        return config
    if d == 0:
        return config._replace(**{p: 1 - getattr(config, p)})
    i = _INDEX[p][getattr(config, p)] + d
    vals = PARAM_VALUES[p]
    return config._replace(**{p: vals[i]}) if 0 <= i < len(vals) else None


def counter_feature(name, x):
    """Scales a counter to roughly [0, 1]. Ranges are from the pilot table."""
    if name.endswith("_pct"):
        return x / 100
    if name == "ncu_smem_bank_conflicts":     # per FLOP: 0 to ~2 (decode), median ~1e-3
        return math.log1p(1000 * x) / 8
    if name == "ncu_l1_to_l2_sectors":        # traffic / minimum traffic: ~1 (decode) to ~64
        return math.log2(1 + x) / 6
    return math.log1p(x) / 3                  # e.g. stall_long_scoreboard: 0 to ~21


def config_features(config):
    return [_INDEX[p][v] / (len(PARAM_VALUES[p]) - 1) for p, v in zip(Config._fields, config)]


class TuningEnv:
    def __init__(self, table, budget=50, counters=True, lam=0.01, shapes=None,
                 start=DEFAULT_START, max_steps=None, seed=None, neighbor_bits=False):
        self.table = table
        self.budget = budget
        self.counters = counters
        self.neighbor_bits = neighbor_bits
        self.lam = lam                      # may be changed between episodes (lam schedule)
        self.shapes = list(shapes) if shapes is not None else table.shapes()
        self.start = start
        self.max_steps = max_steps if max_steps is not None else 4 * budget
        self.rng = random.Random(seed)
        self.session = None
        if budget < 2:
            raise ValueError("budget must be at least 2 (the start config uses the first measurement)")
        self._check_start(start)
        missing = set(self.shapes) - set(table.shapes())
        if missing:
            raise ValueError(f"shapes not in the table: {sorted(missing)}")

    @property
    def num_actions(self):
        return len(ACTIONS)

    def observation_names(self):
        names = ["log_M", "log_N", "log_K", "log_intensity"]
        names += [f"cfg_{p}" for p in Config._fields] + [f"best_{p}" for p in Config._fields]
        names += ["log_gflops", "log_best_gflops", "remaining"]
        if self.counters:
            names += list(self.table.counter_names)
        if self.neighbor_bits:
            names += [f"seen_{action_name(a).replace(' ', '_')}" for a in range(STOP)]
        return names

    @property
    def observation_size(self):
        return len(self.observation_names())

    def reset(self, shape=None, start=None, seed=None):
        if seed is not None:
            self.rng.seed(seed)
        shape = shape if shape is not None else self.rng.choice(self.shapes)
        self.session = Session(self.table, shape, self.budget)
        self.config = start if start is not None else self.start
        self._check_start(self.config)
        self.current, _ = self.session.measure(self.config)
        self.steps = 0
        self.done = False
        return self._observation(), self._info(measured=True)

    def _check_start(self, start):
        if not self.table.has(start):
            raise ValueError(f"start config {start} has no row in the table")

    def action_mask(self):
        """mask[a] is True if action a is allowed from the current config."""
        mask = []
        for a in range(len(ACTIONS)):
            nxt = apply(self.config, a)
            mask.append(a == STOP or (nxt is not None and self.table.has(nxt)))
        return mask

    def step(self, action):
        if self.session is None or self.done:
            raise RuntimeError("call reset() first")
        reward, measured, terminated = 0.0, False, False
        if action == STOP:
            terminated = True
        else:
            nxt = apply(self.config, action)
            if nxt is None or not self.table.has(nxt):
                raise ValueError(f"action {action_name(action)} is masked at {self.config}")
            before = self.session.best_gflops
            self.current, measured = self.session.measure(nxt)
            self.config = nxt
            if measured:
                reward = math.log(self.session.best_gflops) - math.log(before) - self.lam
            terminated = self.session.exhausted
        self.steps += 1
        truncated = not terminated and self.steps >= self.max_steps
        self.done = terminated or truncated
        return self._observation(), reward, terminated, truncated, self._info(measured)

    def _info(self, measured):
        s = self.session
        return {"shape": s.shape, "config": self.config, "measured": measured,
                "used": s.used, "best_config": s.best_config, "best_gflops": s.best_gflops}

    def _observation(self):
        s = self.session
        shape = s.shape
        obs = [math.log2(shape.M) / 16, math.log2(shape.N) / 16, math.log2(shape.K) / 16,
               math.log2(flops(shape) / min_bytes(shape)) / 10]
        obs += config_features(self.config) + config_features(s.best_config)
        obs += [math.log2(self.current.gflops) / 16, math.log2(s.best_gflops) / 16,
                s.remaining / self.budget]
        if self.counters:
            obs += [counter_feature(n, self.current.counters[n]) for n in self.table.counter_names]
        if self.neighbor_bits:  # apply() gives None past the end of a value list: never in the cache
            obs += [float(apply(self.config, a) in s.cache) for a in range(STOP)]
        return obs
