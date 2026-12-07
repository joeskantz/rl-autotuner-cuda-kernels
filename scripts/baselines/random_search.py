"""Uniform random search. Run validation with python -m scripts.baselines.random_search."""

import argparse
from pathlib import Path
from statistics import mean

from scripts.common.seeds import FINAL_SEEDS, TUNING_SEEDS, run_rng
from scripts.common.shapes import TEST_SHAPES, VAL_SHAPES
from scripts.tuning.env import DEFAULT_START
from scripts.tuning.results import run_record, score_session, write_results
from scripts.tuning.session import Session
from scripts.tuning.table import ROOT, load_table

BUDGET = 50


def random_search(table, shape, budget, rng, others):
    """others: every config except the start, built once by the caller."""
    s = Session(table, shape, budget)
    s.measure(DEFAULT_START)
    for c in rng.sample(others, budget - 1):
        s.measure(c)
    return s


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    path = args.out_dir / args.split / "random_search.json"
    if path.exists() and not args.force:
        parser.error(f"{path} already exists; use --out-dir or --force")

    final = args.split == "test"
    shapes, seeds = (TEST_SHAPES, FINAL_SEEDS) if final else (VAL_SHAPES, TUNING_SEEDS)
    table = load_table("data/full", allow_test=final)
    others = [c for c in table.configs() if c != DEFAULT_START]
    runs, scores = [], []
    for shape in shapes:
        for seed in seeds:
            session = random_search(table, shape, BUDGET, run_rng(seed, shape), others)
            runs.append(run_record(session, seed))
            if not final:
                scores.append(score_session(session))
    write_results(path, "random_search", args.split, runs, budget=BUDGET, force=args.force)
    print(f"{path}: {len(runs)} runs" + (f", validation score {mean(scores):.6f}" if scores else ""))


if __name__ == "__main__":
    main()
