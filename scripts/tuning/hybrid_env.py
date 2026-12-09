"""The portfolio-jump hybrid (TUNING_SPEC.md, "Extensions", extension 2): TuningEnv plus a JUMP
action that measures the next portfolio candidate not yet measured this episode.

  rankings = shape_rankings(table, train_shapes, train_shapes + eval_shapes)
  env = HybridTuningEnv(table, rankings, lam=0.003, shapes=train_shapes)

Actions: TuningEnv's 17 (indices unchanged, STOP = 16) plus JUMP = 17. Local moves continue from
wherever the agent is, including a config it jumped to. A candidate already measured (by an
earlier jump or by local moves) is skipped, so a JUMP always uses one measurement; it is
masked only once the ranking runs out. The reward is TuningEnv's. There is no fallback: when
the agent stops, the run ends.

State: TuningEnv's without counters, with the neighbor bits, plus jump_rank: the position in the
ranking of the candidate the next JUMP would measure, / budget, capped at 1 (0 = the top
candidate). It says how deep into the ranking the agent has gone.

Rankings (shape_rankings): a training shape's ranking is built from the other training shapes
(leave one shape out), so its candidates never come from its own table; any other shape's
ranking is built from all training shapes, as for the portfolio baseline.
"""

import math

from scripts.baselines.portfolio import build_rankings
from scripts.tuning.env import ACTIONS, TuningEnv

JUMP = len(ACTIONS)  # 17


def shape_rankings(table, train_shapes, shapes):
    """{shape: ranked candidate configs, without DEFAULT_START} for each shape in shapes: a
    training shape ranks on the other training shapes, any other shape on all of them."""
    train_shapes = list(dict.fromkeys(train_shapes))
    cache, out = {}, {}  # cache: shape left out (None: none) -> {M: ranking}
    for shape in dict.fromkeys(shapes):
        leave_out = shape if shape in train_shapes else None
        if leave_out not in cache:
            cache[leave_out] = build_rankings(table, [s for s in train_shapes if s != leave_out])
        if shape.M not in cache[leave_out]:
            raise ValueError(f"no other training shape with M = {shape.M} to rank for {shape}")
        out[shape] = cache[leave_out][shape.M]
    return out


class HybridTuningEnv(TuningEnv):
    def __init__(self, table, rankings, **kwargs):
        """rankings: {shape: candidate list} covering every shape the env may be reset to
        (shape_rankings). kwargs go to TuningEnv; counters are off and neighbor bits on."""
        if kwargs.pop("counters", False) or not kwargs.pop("neighbor_bits", True):
            raise ValueError("the hybrid's state has no counters and has the neighbor bits")
        self.candidates = None  # set at reset; super().__init__ doesn't observe
        super().__init__(table, counters=False, neighbor_bits=True, **kwargs)
        self.rankings = rankings
        missing = set(self.shapes) - set(rankings)
        if missing:
            raise ValueError(f"no ranking for {sorted(missing)}")

    @property
    def num_actions(self):
        return len(ACTIONS) + 1

    def observation_names(self):
        return super().observation_names() + ["jump_rank"]

    def reset(self, shape=None, start=None, seed=None):
        if shape is not None and shape not in self.rankings:
            raise ValueError(f"no ranking for {shape}")
        self.candidates, self.next_jump = None, 0  # super().reset() picks the shape and observes
        obs, info = super().reset(shape=shape, start=start, seed=seed)
        self.candidates = self.rankings[self.session.shape]
        self._skip_measured()
        return self._observation(), info

    def _skip_measured(self):
        while self.next_jump < len(self.candidates) and self.candidates[self.next_jump] in self.session.cache:
            self.next_jump += 1

    def action_mask(self):
        return super().action_mask() + [self.next_jump < len(self.candidates)]

    def step(self, action):
        if action != JUMP:
            result = super().step(action)
            self._skip_measured()  # a local move may have measured the next candidate
            return (self._observation(),) + result[1:]
        if self.session is None or self.done:
            raise RuntimeError("call reset() first")
        if self.next_jump >= len(self.candidates):
            raise ValueError("JUMP is masked: the ranking has run out")
        before = self.session.best_gflops
        self.config = self.candidates[self.next_jump]
        self.current, measured = self.session.measure(self.config)
        assert measured  # measured candidates are skipped
        self._skip_measured()
        reward = math.log(self.session.best_gflops) - math.log(before) - self.lam
        terminated = self.session.exhausted
        self.steps += 1
        truncated = not terminated and self.steps >= self.max_steps
        self.done = terminated or truncated
        return self._observation(), reward, terminated, truncated, self._info(measured)

    def _observation(self):
        if self.candidates is None:  # inside super().reset(); that observation is discarded
            return super()._observation() + [0.0]
        return super()._observation() + [min(self.next_jump, self.budget) / self.budget]
