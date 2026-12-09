"""Portfolio + steepest-ascent hill climbing: the hybrid's non-learned control (TUNING_SPEC.md,
"Extensions", extension 2). Run from the repository root:

  python -m scripts.baselines.portfolio_hill_climbing                  # validation
  python -m scripts.baselines.portfolio_hill_climbing --split test

Measure the default start, then the first K candidates of the portfolio ranking (portfolio.py),
then climb from the best config found: measure every one-move neighbor of it (in ACTIONS order,
skipping configs already measured), move to the best if it improved, and stop when a full
neighborhood brings no improvement. No portfolio tail: like the hybrid, a run may end before
the budget. Deterministic; K = 5 was picked in the preliminary validation analysis (3/5/10).
"""

import argparse
from pathlib import Path
from statistics import mean

from scripts.baselines.portfolio import build_rankings
from scripts.common.shapes import TEST_SHAPES, TRAIN_SHAPES, TUNE_TRAIN_SHAPES, VAL_SHAPES
from scripts.tuning.env import DEFAULT_START, STOP, apply
from scripts.tuning.results import run_record, score_session, write_results
from scripts.tuning.session import Session
from scripts.tuning.table import ROOT, load_table

BUDGET = 50
K = 5


def portfolio_hill_climb(table, shape, ranking, k=K, budget=BUDGET):
    """Return a finished Session. ranking: the portfolio's candidates for the shape's M."""
    if not 0 < k < budget:
        raise ValueError("k must be between 1 and budget - 1")
    session = Session(table, shape, budget)
    session.measure(DEFAULT_START)
    for config in ranking[:k]:
        session.measure(config)
    while not session.exhausted:
        center = session.best_config
        for action in range(STOP):
            neighbor = apply(center, action)
            if neighbor is None or not table.has(neighbor) or neighbor in session.cache:
                continue
            session.measure(neighbor)
            if session.exhausted:
                break
        if session.best_config == center:  # no neighbor beat it: a local optimum
            break
    return session


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    path = args.out_dir / args.split / "portfolio_hill_climbing.json"
    if path.exists() and not args.force:
        parser.error(f"{path} already exists; use --out-dir or --force")

    final = args.split == "test"
    training, evaluate = (TRAIN_SHAPES, TEST_SHAPES) if final else (TUNE_TRAIN_SHAPES, VAL_SHAPES)
    table = load_table("data/full", allow_test=final)
    rankings = build_rankings(table, training)
    sessions = [portfolio_hill_climb(table, shape, rankings[shape.M]) for shape in evaluate]
    write_results(path, "portfolio_hill_climbing", args.split, [run_record(s, seed=None) for s in sessions],
                  setting={"k": K, "target": 0.9}, budget=BUDGET, force=args.force)
    print(f"{path}: {len(sessions)} runs, measurements used: {[s.used for s in sessions]}")
    if not final:
        print(f"validation score {mean(score_session(s) for s in sessions):.6f}")


if __name__ == "__main__":
    main()
