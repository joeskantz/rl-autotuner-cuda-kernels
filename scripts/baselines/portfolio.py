"""Rank configurations on training shapes, then measure them in order on a new shape.

Run validation with python -m scripts.baselines.portfolio from the repository root.
"""

import argparse
from pathlib import Path
from statistics import mean

from scripts.common.shapes import TEST_SHAPES, TRAIN_SHAPES, TUNE_TRAIN_SHAPES, VAL_SHAPES
from scripts.tuning.env import DEFAULT_START
from scripts.tuning.results import run_record, score_session, write_results
from scripts.tuning.session import Session
from scripts.tuning.table import ROOT, load_table

BUDGET = 50
TARGET = 0.90


def build_rankings(table, training_shapes):
    """Rank by target hits, then mean fraction of best, separately for each M."""
    configs = table.configs()
    rankings = {}
    for m in sorted({s.M for s in training_shapes}):
        hits = [0] * len(configs)
        totals = [0.0] * len(configs)
        for shape in training_shapes:
            if shape.M != m:
                continue
            best = table.best_gflops(shape)
            for i, speed in enumerate(table.gflops(shape)):
                hits[i] += speed >= TARGET * best
                totals[i] += speed / best

        # Every config has the same number of training shapes in this group,
        # so ordering by total fraction also orders by mean fraction.
        order = sorted(range(len(configs)), key=lambda i: (-hits[i], -totals[i], configs[i]))
        rankings[m] = [configs[i] for i in order if configs[i] != DEFAULT_START]
    return rankings


def portfolio(table, shape, rankings, budget=BUDGET):
    candidates = rankings[shape.M]
    if budget > len(candidates) + 1:
        raise ValueError("budget exceeds the number of distinct configurations")
    session = Session(table, shape, budget)
    session.measure(DEFAULT_START)
    for config in candidates[:budget - 1]:
        session.measure(config)
    return session


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    path = args.out_dir / args.split / "portfolio.json"
    if path.exists() and not args.force:
        parser.error(f"{path} already exists; use --out-dir or --force")

    final = args.split == "test"
    training, evaluate = (TRAIN_SHAPES, TEST_SHAPES) if final else (TUNE_TRAIN_SHAPES, VAL_SHAPES)
    table = load_table("data/full", allow_test=final)
    rankings = build_rankings(table, training)
    sessions = [portfolio(table, shape, rankings) for shape in evaluate]
    write_results(path, "portfolio", args.split, [run_record(s, seed=None) for s in sessions],
                  setting={"target": TARGET}, budget=BUDGET, force=args.force)
    print(f"{path}: {len(sessions)} runs")
    if not final:
        print(f"validation score {mean(score_session(s) for s in sessions):.6f}")


if __name__ == "__main__":
    main()
