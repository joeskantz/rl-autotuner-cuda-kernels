"""Gaussian-process Bayesian optimization on the discrete GEMM design space.

Run validation with: python -m scripts.baselines.bayes_opt
For the final evaluation, pass --split test --initial-samples N --length-scale L.
"""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.special import ndtr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from threadpoolctl import threadpool_limits

from scripts.common.seeds import FINAL_SEEDS, TUNING_SEEDS, run_rng
from scripts.common.shapes import TEST_SHAPES, VAL_SHAPES
from scripts.tuning.env import DEFAULT_START, config_features
from scripts.tuning.results import run_record, score_session, write_results
from scripts.tuning.session import Session
from scripts.tuning.table import ROOT, load_table

BUDGET = 50
INITIAL_SAMPLES = (5, 10)  # includes DEFAULT_START
LENGTH_SCALES = (0.5, 1.0)
CANDIDATES = 256


def expected_improvement(mean_log, std_log, best_log):
    """Expected positive improvement over the best observed log throughput."""
    gain = mean_log - best_log
    z = np.divide(gain, std_log, out=np.zeros_like(gain), where=std_log > 0)
    ei = gain * ndtr(z) + std_log * np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    return np.where(std_log > 0, ei, np.maximum(gain, 0))


def bayes_opt(table, shape, seed, initial_samples, length_scale, *, budget=BUDGET, features=None):
    configs = table.configs()  # stable ordering shared by all shapes
    if not 1 <= initial_samples <= budget <= len(configs) or length_scale <= 0:
        raise ValueError("invalid initialization size, measurement budget or length scale")
    if features is None:
        features = np.array([config_features(c) for c in configs])
    rng = run_rng(seed, shape)
    session = Session(table, shape, budget)
    model = GaussianProcessRegressor(kernel=Matern(length_scale=length_scale, nu=2.5),
                                     alpha=1e-6, optimizer=None, normalize_y=True)
    # Sample positions from this shrinking list so acquisition never requests a repeat.
    available = list(range(len(configs)))
    position = configs.index(DEFAULT_START)
    observed, log_gflops = [], []
    while True:
        index = available[position]
        available[position] = available[-1]
        available.pop()
        measurement, _ = session.measure(configs[index])
        observed.append(index)
        log_gflops.append(np.log(measurement.gflops))
        if session.exhausted:
            return session
        if session.used < initial_samples:
            position = rng.randrange(len(available))
            continue
        model.fit(features[observed], log_gflops)
        positions = rng.sample(range(len(available)), min(CANDIDATES, len(available)))
        candidates = [available[p] for p in positions]
        pred, std = model.predict(features[candidates], return_std=True)
        improvement = expected_improvement(pred, std, max(log_gflops))
        position = positions[np.argmax(improvement)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--initial-samples", type=int, choices=INITIAL_SAMPLES)
    parser.add_argument("--length-scale", type=float, choices=LENGTH_SCALES)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    final = args.split == "test"
    if final and (args.initial_samples is None or args.length_scale is None):
        parser.error("test requires both hyperparameters chosen on validation")
    table = load_table("data/full", allow_test=final)
    features = np.array([config_features(c) for c in table.configs()])
    shapes, seeds = (TEST_SHAPES, FINAL_SEEDS) if final else (VAL_SHAPES, TUNING_SEEDS)
    grid = product([args.initial_samples] if args.initial_samples else INITIAL_SAMPLES,
                   [args.length_scale] if args.length_scale else LENGTH_SCALES)
    with threadpool_limits(limits=1):  # small GP matrices
        for initial, scale in grid:
            path = args.out_dir / args.split / f"bayes_opt-init{initial}-scale{scale}.json"
            if path.exists() and not args.force:
                parser.error(f"{path} already exists; use --out-dir or --force")
            runs, scores = [], []
            for shape in shapes:
                for seed in seeds:
                    session = bayes_opt(table, shape, seed, initial, scale, features=features)
                    runs.append(run_record(session, seed))
                    if not final:
                        scores.append(score_session(session))
            setting = {"initial_samples": initial, "length_scale": scale, "kernel": "matern_2.5",
                       "acquisition": "expected_improvement", "candidates": CANDIDATES}
            write_results(path, "bayes_opt", args.split, runs, setting=setting, budget=BUDGET,
                          packages=("numpy", "scipy", "scikit-learn"), force=args.force)
            print(f"{path}: {len(runs)} runs" + (f", validation score {mean(scores):.6f}" if scores else ""),
                  flush=True)


if __name__ == "__main__":
    main()
