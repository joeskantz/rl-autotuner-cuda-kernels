"""Seeds shared by PPO and the baselines (TUNING_SPEC.md, decision 8).

  for seed in TUNING_SEEDS:            # choosing hyperparameters, validation shapes only
  for seed in FINAL_SEEDS:             # the reported runs, test shapes
      rng = run_rng(seed, shape)       # a baseline's generator for one (seed, shape) run

The two sets are disjoint, so hyperparameters are never chosen on the runs that are
reported. Standard library only.
"""

import random

TUNING_SEEDS = (100, 101, 102, 103, 104)

# Drawn once at random on 2026-12-05, before any final run. Never change or reorder.
FINAL_SEEDS = (
    40717, 66079, 247045, 273890, 286747, 370927, 381603, 445036, 454539, 518996,
    520655, 535831, 551372, 560982, 604447, 631625, 670227, 683767, 692202, 715994,
    741145, 741462, 767329, 797325, 820073, 883173, 907894, 982291, 986360, 992998,
)

assert len(FINAL_SEEDS) == 30 and len(set(FINAL_SEEDS)) == 30
assert not set(TUNING_SEEDS) & set(FINAL_SEEDS)


def run_rng(seed, shape):
    """Generator for one baseline run: its own stream per (seed, shape) pair, so adding or
    removing a shape doesn't change the other shapes' runs. String seeds are hashed with
    SHA-512, so the stream is the same on every machine and Python run."""
    return random.Random(f"{seed}-{shape}")
