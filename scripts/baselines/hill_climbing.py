"""Greedy first-improvement hill climbing. Run from the repository root:

  python -m scripts.baselines.hill_climbing                         # validation grid
  python -m scripts.baselines.hill_climbing --split test --restart-after N

For the final run replace N with the selected validation setting (0 = local optima only).
"""

import argparse
from pathlib import Path
from statistics import mean

from scripts.common.seeds import FINAL_SEEDS, TUNING_SEEDS, run_rng
from scripts.common.shapes import TEST_SHAPES, VAL_SHAPES
from scripts.tuning.env import DEFAULT_START, STOP, apply
from scripts.tuning.results import run_record, score_session, write_results
from scripts.tuning.session import Session
from scripts.tuning.table import ROOT, load_table

BUDGET = 50
RESTART_INTERVALS = (0, 10, 25)


def hill_climb(table, shape, seed, restart_after, budget=BUDGET):
    """Return a finished Session. Each climb's first measurement counts toward its interval."""
    configs = table.configs()
    if budget > len(configs) or restart_after < 0:
        raise ValueError("budget must fit the design space and restart_after must be nonnegative")
    session = Session(table, shape, budget)
    rng = run_rng(seed, shape)
    current = DEFAULT_START
    while True:
        # Reset the per-climb allowance, keeping the run's cache and best-so-far.
        allowance = restart_after or budget
        climb_end = min(budget, session.used + allowance)
        measurement, _ = session.measure(current)
        while session.used < climb_end:
            actions = list(range(STOP))
            rng.shuffle(actions)
            for action in actions:
                neighbor = apply(current, action)
                if neighbor is None or not table.has(neighbor):
                    continue
                candidate, _ = session.measure(neighbor)
                if candidate.gflops > measurement.gflops:
                    current, measurement = neighbor, candidate
                    break
                if session.used == climb_end:
                    break
            else:
                # Full neighborhood inspected without a strict improvement.
                break
        if session.exhausted:
            return session
        current = rng.choice([c for c in configs if c not in session.cache])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--restart-after", type=int, choices=RESTART_INTERVALS,
                        help="new measurements per climb (0: restart only at a local optimum)")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    final = args.split == "test"
    if final and args.restart_after is None:
        parser.error("--split test requires the setting chosen on validation via --restart-after")
    intervals = RESTART_INTERVALS if args.restart_after is None else (args.restart_after,)
    table = load_table("data/full", allow_test=final)
    for interval in intervals:
        runs, scores = [], []
        for shape in TEST_SHAPES if final else VAL_SHAPES:
            for seed in FINAL_SEEDS if final else TUNING_SEEDS:
                session = hill_climb(table, shape, seed, interval)
                runs.append(run_record(session, seed))
                if not final:
                    scores.append(score_session(session))
        path = args.out_dir / args.split / f"hill_climbing-restart_after{interval}.json"
        write_results(path, "hill_climbing", args.split, runs, budget=BUDGET,
                      setting={"restart_after": interval}, force=args.force)
        print(f"{path}: {len(runs)} runs" + (f", validation score {mean(scores):.6f}" if scores else ""))


if __name__ == "__main__":
    main()
