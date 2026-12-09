"""Results files and the primary score, shared by PPO and the baselines (TUNING_SPEC.md,
"Results format" and "Evaluation").

  runs = [run_record(session, seed) for seed, session in ...]
  write_results("results/validation/hill_climbing-restarts5.json", "hill_climbing",
                "validation", runs, setting={"restarts": 5}, packages=("numpy",))
  data = read_results(path)

  score_session(session)                        # primary score of one finished run
  primary_score(history, best_gflops, budget)   # the same, from a results file

Every method writes the same format, and every metric is computed from `history` by the
evaluation code, never by the methods themselves.
"""

import json
from pathlib import Path

from scripts.common.provenance import provenance
from scripts.tuning.table import ROOT

METHODS = ("random_search", "hill_climbing", "bayes_opt", "portfolio", "ppo_counters", "ppo_no_counters",
           # added after the main evaluation (TUNING_SPEC.md, "Extensions"):
           "ppo_neighbor_bits", "ppo_hybrid", "portfolio_hill_climbing")
SPLITS = ("validation", "test")  # validation: tuning seeds; test: final seeds


def run_record(session, seed):
    """One run as stored in a results file. seed is None for the deterministic portfolio."""
    return {
        "shape": str(session.shape),
        "seed": seed,
        "history": list(session.history),            # best gflops after each measurement
        "configs": [str(c) for c in session.trace],  # measured configs, in order
    }


def write_results(path, method, split, runs, setting=None, table="full", budget=50,
                  packages=(), force=False):
    """Writes one method's runs for one split and setting. Refuses to overwrite an existing
    file unless force=True. packages: distributions whose versions go in the provenance."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    for r in runs:
        if not 1 <= len(r["history"]) <= budget:
            raise ValueError(f"{r['shape']} seed {r['seed']}: history has {len(r['history'])} "
                             f"measurements, budget is {budget}")
    path = Path(path)
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists; pass force=True to overwrite")
    data = {
        "method": method,
        "split": split,
        "table": table,
        "budget": budget,
        "setting": setting or {},
        "provenance": provenance(ROOT, packages),
        "runs": list(runs),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1))


def read_results(path):
    return json.loads(Path(path).read_text())


def primary_score(history, best_gflops, budget=50):
    """Mean fraction of best over measurements 1..budget: the normalized area under the
    best-so-far curve. A run that stopped early keeps its final best for the rest."""
    if not history:
        return 0.0
    if len(history) > budget:
        raise ValueError(f"history has {len(history)} measurements, budget is {budget}")
    padded = list(history) + [history[-1]] * (budget - len(history))
    return sum(padded) / (budget * best_gflops)


def score_session(session):
    return primary_score(session.history, session.table.best_gflops(session.shape), session.budget)
