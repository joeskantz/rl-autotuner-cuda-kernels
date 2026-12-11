"""Sensitivity of each PPO variant to its grid hyperparameters (TUNING_SPEC.md, decision 10).

  uv run python -m scripts.tuning.sensitivity

Reads every results/validation/ppo_*.json (the λ × network grid, 5 tuning seeds each) and writes
results/evaluation/validation/sensitivity.md (also printed): per setting, the validation primary
score as the mean over agents of each agent's mean over the validation shapes, a Student-t 95%
interval over the agents (5 seeds are too few for a percentile bootstrap), and the worst and best
agent. The setting marked chosen is the one with the highest mean, as in evaluate.py.
"""

from collections import defaultdict

import numpy as np
from scipy import stats

from scripts.common.seeds import TUNING_SEEDS
from scripts.common.shapes import VAL_SHAPES
from scripts.tuning.evaluate import STYLE, Method
from scripts.tuning.results import read_results
from scripts.tuning.table import ROOT, load_table


def t_interval(x, level=0.95):
    """(mean, half-width) of a Student-t interval for the mean of x."""
    x = np.asarray(x, float)
    return x.mean(), stats.t.ppf((1 + level) / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def settings(table):
    """{method: [(setting, per-agent primary scores)]} for every PPO validation file."""
    out = defaultdict(list)
    rng = np.random.default_rng(0)  # Method draws bootstrap indices; unused here
    for path in sorted((ROOT / "results" / "validation").glob("ppo_*.json")):
        data = read_results(path)
        m = Method(data["method"], data, VAL_SHAPES, TUNING_SEEDS, table, rng)
        out[data["method"]].append((data["setting"], m.score.mean(1)))
    return out


def report(grid):
    out = ["# Sensitivity: validation primary score per PPO setting\n",
           f"{len(TUNING_SEEDS)} agents (tuning seeds) per setting, each scored on the {len(VAL_SHAPES)} "
           "validation shapes. Mean [Student-t 95% interval] over agents; worst and best agent.\n"]
    for name in (n for n in STYLE if n in grid):
        rows = sorted(grid[name], key=lambda r: (r[0]["lam"], r[0]["net_arch"]))
        chosen = max(rows, key=lambda r: r[1].mean())[0]
        out += [f"## {STYLE[name][0]} (`{name}`)\n", "| λ | Network | Score | Worst | Best | |",
                "|---|---|---|---|---|---|"]
        for setting, scores in rows:
            mean, half = t_interval(scores)
            net = "×".join(map(str, setting["net_arch"]))
            mark = "chosen" if setting == chosen else ""
            out.append(f"| {setting['lam']:g} | {net} | {mean:.4f} [{mean - half:.4f}, {mean + half:.4f}] | "
                       f"{scores.min():.4f} | {scores.max():.4f} | {mark} |")
        out.append("")
    return "\n".join(out)


def main():
    text = report(settings(load_table(ROOT / "data" / "full")))
    path = ROOT / "results" / "evaluation" / "validation" / "sensitivity.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(text + f"\nwrote {path}")


if __name__ == "__main__":
    main()
