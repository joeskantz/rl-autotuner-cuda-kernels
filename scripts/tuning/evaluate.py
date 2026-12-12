"""Evaluate every method's results (TUNING_SPEC.md, "Evaluation" and "Proposal success criteria").

  uv run python -m scripts.tuning.evaluate              # results/test/*.json, the final evaluation
  uv run python -m scripts.tuning.evaluate validation   # results/validation/: each method's best setting

Writes results/evaluation/<split>/summary.md (also printed) and curves.png. Methods without a
results file are left out, so rerun it as files arrive. Methods added after the main evaluation
(TUNING_SPEC.md, "Extensions") get their own sections and never change questions 1 and 2.

A unit is a PPO agent or a baseline seed; each has one run per shape. Bootstrap intervals
resample PPO agents, or baseline runs within each shape; the portfolio is deterministic.
"""

import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import mannwhitneyu

from scripts.common.seeds import FINAL_SEEDS, TUNING_SEEDS
from scripts.common.shapes import TEST_SHAPES, VAL_SHAPES
from scripts.tuning.results import primary_score, read_results
from scripts.tuning.table import ROOT, load_table

BUDGET, B = 50, 10_000
# Fixed per method (color follows the method, not its rank)
STYLE = {"ppo_counters": ("PPO, counters", "#257de0"), "ppo_no_counters": ("PPO, no counters", "#f47230"),
         "bayes_opt": ("Bayesian opt.", "#00b894"), "portfolio": ("Portfolio", "#f2a600"),
         "hill_climbing": ("Hill climbing", "#ee7fac"), "random_search": ("Random search", "#008a17"),
         "ppo_neighbor_bits": ("PPO + neighbor bits", "#7a4fd6"), "ppo_hybrid": ("PPO hybrid (jump)", "#c0392b"),
         "portfolio_hill_climbing": ("Portfolio + hill climbing", "#8d6e63")}
SUBSETS = ("all", "decode", "prefill")
MAIN_PPO = ("ppo_counters", "ppo_no_counters")  # questions 1 and 2
EXTENSIONS = ("ppo_neighbor_bits", "ppo_hybrid", "portfolio_hill_climbing")  # never in questions 1 and 2


class Method:
    """One method's runs as (unit × shape) arrays, plus its bootstrap indices."""

    def __init__(self, name, data, shapes, seeds, table, rng):
        self.name, self.setting = name, data["setting"]
        runs = {(r["seed"], r["shape"]): r["history"] for r in data["runs"]}
        units = [None] if all(r["seed"] is None for r in data["runs"]) else list(seeds)
        missing = [(u, str(s)) for u in units for s in shapes if (u, str(s)) not in runs]
        if missing or len(runs) != len(units) * len(shapes):
            sys.exit(f"{name}: runs don't match the split's seeds × shapes (missing e.g. {missing[:2]})")
        best = np.array([table.best_gflops(s) for s in shapes])
        hist = [[runs[(u, str(s))] for s in shapes] for u in units]
        pad = lambda h: h + [h[-1]] * (BUDGET - len(h))  # a stopped run keeps its final best
        self.curve = np.array([[pad(h) for h in row] for row in hist]) / best[None, :, None]  # (U, S, 50)
        self.score = np.array([[primary_score(h, b) for h, b in zip(row, best)] for row in hist])
        self.n90, self.n95 = (np.where((self.curve >= f).any(2), (self.curve >= f).argmax(2) + 1, BUDGET + 1)
                              for f in (0.9, 0.95))  # never reached: 51
        U, S = self.score.shape
        rows = (np.zeros((B, 1, 1), int) if U == 1 else rng.integers(U, size=(B, U, 1)) if name.startswith("ppo")
                else rng.integers(U, size=(B, U, S)))
        self.idx = (rows, np.arange(S)[None, None, :])

    def at(self, n):
        return self.curve[:, :, n - 1]

    def estimate(self, arr, mask, unit_median=False):
        """(point, bootstrap samples) of the mean over units and shapes in mask, or with
        unit_median, the mean over units of each unit's median over those shapes."""
        f = (lambda x: np.median(x[..., mask], -1).mean(-1)) if unit_median else (lambda x: x[..., mask].mean((-2, -1)))
        return f(arr[None])[0], f(arr[self.idx])


def ci(samples):
    return np.percentile(samples, [2.5, 97.5])


def fmt(point, samples, digits=3, sign=""):
    lo, hi = ci(samples)
    f = lambda v: f"{v:{sign}.{digits}f}"
    return f(point) if lo == hi else f"{f(point)} [{f(lo)}, {f(hi)}]"


def verdict(diff, higher_is_better):
    lo, hi = ci(diff)
    good, bad = (lo > 0, hi < 0) if higher_is_better else (hi < 0, lo > 0)
    return "beats" if good else "loses" if bad else "matches"


def holm(pvalues):
    order, adjusted, running = np.argsort(pvalues), [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def load(split, table, rng):
    shapes, seeds = (TEST_SHAPES, FINAL_SEEDS) if split == "test" else (VAL_SHAPES, TUNING_SEEDS)
    files = defaultdict(list)
    for path in sorted((ROOT / "results" / split).glob("*.json")):
        data = read_results(path)
        files[data["method"]].append((path.name, data))
    if split == "test" and any(len(v) > 1 for v in files.values()):
        sys.exit(f"results/test/ has more than one file for a method: {dict(files)}")
    methods = {}
    for name in STYLE:
        candidates = [Method(name, data, shapes, seeds, table, rng) for _, data in files.get(name, [])]
        if candidates:  # validation: the setting with the highest primary score (decision 10)
            methods[name] = max(candidates, key=lambda m: m.score.mean())
    if not methods:
        sys.exit(f"no results files in results/{split}/")
    masks = {"all": np.ones(len(shapes), bool), "decode": np.array([s.M == 1 for s in shapes]),
             "prefill": np.array([s.M == 512 for s in shapes])}
    return methods, shapes, masks


def report(split, methods, shapes, masks):
    out = [f"# Evaluation: {split} split\n"]
    out += [f"- **{STYLE[n][0]}** (`{n}`): " + ("deterministic, 1 run per shape" if m.score.shape[0] == 1 else
            f"{m.score.shape[0]} units") + f", setting `{m.setting}`" for n, m in methods.items()]
    out.append("\nIntervals: 95% percentile bootstrap, 10,000 resamples. Measurements to 90%: mean over units of each "
               "unit's median over shapes, never reached = 51.\n")

    for subset in SUBSETS:
        mask = masks[subset]
        out += [f"## Summary: {subset} shapes\n",
                "| Method | Primary score | Reach 90% | Reach 95% | Measurements to 90% | Best after 10 | after 25 | after 50 |",
                "|---|---|---|---|---|---|---|---|"]
        for n, m in sorted(methods.items(), key=lambda kv: -kv[1].score[:, mask].mean()):
            cells = [fmt(*m.estimate(m.score, mask)),
                     f"{(m.n90[:, mask] <= BUDGET).mean():.0%}", f"{(m.n95[:, mask] <= BUDGET).mean():.0%}",
                     fmt(*m.estimate(m.n90.astype(float), mask, unit_median=True), digits=1)]
            cells += [fmt(*m.estimate(m.at(k), mask)) for k in (10, 25, 50)]
            out.append(f"| {STYLE[n][0]} | " + " | ".join(cells) + " |")
        out.append("")

    out += ["## Per shape: reach 90% / median measurements to 90% (never reached = infinite)\n",
            "| Shape | " + " | ".join(STYLE[n][0] for n in methods) + " |", "|---" * (len(methods) + 1) + "|"]
    for j, s in enumerate(shapes):
        cells = []
        for m in methods.values():
            med = np.median(np.where(m.n90[:, j] > BUDGET, np.inf, m.n90[:, j]))
            cells.append(f"{(m.n90[:, j] <= BUDGET).mean():.0%} / {'>50' if np.isinf(med) else f'{med:g}'}")
        out.append(f"| `{s}` | " + " | ".join(cells) + " |")
    out.append("")

    on, off = methods.get("ppo_counters"), methods.get("ppo_no_counters")
    if on and off:
        out += ["## Question 1: do profiler counters help?\n",
                "Mann–Whitney U (two-sided) on per-agent primary scores, counters on vs. off. Effect size: U / (n₁·n₂), "
                "the chance a counters-on agent beats a counters-off agent. Decode and prefill are secondary "
                "(Holm–Bonferroni).\n",
                "| Shapes | Mean score on − off | U | Effect size | p | p (Holm) |", "|---|---|---|---|---|---|"]
        out += mann_whitney_rows(on, off, masks)
        out += ["", "Proposal criterion: counters-on measurements to 90% ≤ 0.75 × counters-off.\n",
                "| Shapes | Counters on | Counters off | Ratio | Met? | Difference |", "|---|---|---|---|---|---|"]
        for subset in SUBSETS:
            (pa, sa), (pb, sb) = (m.estimate(m.n90.astype(float), masks[subset], unit_median=True) for m in (on, off))
            lo, hi = ci(sa / sb)
            met = "yes" if hi <= 0.75 else "no" if lo > 0.75 else "unclear"
            out.append(f"| {subset} | {pa:.2f} | {pb:.2f} | {pa / pb:.3f} [{lo:.3f}, {hi:.3f}] | {met} | "
                       f"{fmt(pa - pb, sa - sb, 2, '+')} |")
        out.append("")

    ppo = [m for n, m in methods.items() if n in MAIN_PPO]
    baselines = [m for n, m in methods.items() if not n.startswith("ppo") and n not in EXTENSIONS]
    if ppo and baselines:
        ours = max(ppo, key=lambda m: m.score.mean())
        out += ["## Question 2: PPO vs. the baselines\n",
                f"Our approach: **{STYLE[ours.name][0]}** (the better PPO condition by primary score), all agents. "
                "Cells: our approach − baseline [95% CI]; *beats* / *loses* when the interval excludes 0, else "
                "*matches*. Fewer measurements and higher fractions are better.\n",
                "| Baseline | Metric | " + " | ".join(SUBSETS) + " |", "|---|---|---|---|---|"]
        rows, verdicts = comparison_rows(ours, baselines, masks)
        out += rows
        get = lambda b, label, subset="all": verdicts.get((b, label, subset))
        tiers = [("Minimum: beats random search on measurements to 90%",
                  [get("random_search", "Measurements to 90%")], {"beats"}),
                 ("Target: matches or beats Bayesian optimization after 25 and 50 measurements",
                  [get("bayes_opt", "Best after 25"), get("bayes_opt", "Best after 50")], {"beats", "matches"}),
                 ("Strong: beats Bayesian optimization after 10 and 25 measurements",
                  [get("bayes_opt", "Best after 10"), get("bayes_opt", "Best after 25")], {"beats"})]
        out += ["", "| Proposal tier (all shapes) | Result |", "|---|---|"]
        for label, vs, ok in tiers:
            result = "no results yet" if None in vs else "met" if all(v in ok for v in vs) else "not met"
            out.append(f"| {label} | {result} ({', '.join(v or '–' for v in vs)}) |")
        if get("bayes_opt", "Best after 10", "decode"):
            out.append(f"\nStrong tier on decode shapes: after 10 *{get('bayes_opt', 'Best after 10', 'decode')}*, "
                       f"after 25 *{get('bayes_opt', 'Best after 25', 'decode')}*.")

    bits = methods.get("ppo_neighbor_bits")
    if bits and off:
        out += ["\n## Extension: neighbor bits (added after the main evaluation)\n",
                "PPO + neighbor bits vs. PPO, no counters: the same state plus, for each move, whether its config "
                "was already measured. Mann–Whitney U (two-sided) on per-agent primary scores; effect size: the "
                "chance a neighbor-bits agent beats a no-counters agent. Decode and prefill are secondary "
                "(Holm–Bonferroni).\n",
                "| Shapes | Mean score bits − no bits | U | Effect size | p | p (Holm) |", "|---|---|---|---|---|---|"]
        out += mann_whitney_rows(bits, off, masks)
        out += ["", "| Shapes | Measurements to 90%, bits | no bits | Difference |", "|---|---|---|---|"]
        for subset in SUBSETS:
            (pa, sa), (pb, sb) = (m.estimate(m.n90.astype(float), masks[subset], unit_median=True) for m in (bits, off))
            out.append(f"| {subset} | {pa:.2f} | {pb:.2f} | {fmt(pa - pb, sa - sb, 2, '+')} |")

    hybrid = methods.get("ppo_hybrid")
    others = [methods[n] for n in ("portfolio_hill_climbing", "portfolio", "ppo_neighbor_bits") if n in methods]
    if hybrid and others:
        out += ["\n## Extension: portfolio-jump hybrid (added after the main evaluation)\n",
                "PPO hybrid (neighbor-bits state plus a JUMP action to the next unmeasured portfolio candidate) "
                "vs. its non-learned control (portfolio + hill climbing), the portfolio, and PPO + neighbor bits. "
                "Cells: hybrid − other [95% CI]; *beats* / *loses* when the interval excludes 0, else *matches*.\n",
                "| Compared with | Metric | " + " | ".join(SUBSETS) + " |", "|---|---|---|---|---|"]
        out += comparison_rows(hybrid, others, masks, with_score=True)[0]
    return "\n".join(out) + "\n"


def comparison_rows(ours, others, masks, with_score=False):
    """Table rows of ours − other per metric and subset, and {(other, metric, subset): verdict}."""
    metrics = ([("Primary score", lambda m: m.score, False, True)] if with_score else []) + \
              [("Measurements to 90%", lambda m: m.n90.astype(float), True, False)] + \
              [(f"Best after {k}", lambda m, k=k: m.at(k), False, True) for k in (10, 25, 50)]
    rows, verdicts = [], {}
    for other in others:
        for label, arr, unit_median, higher in metrics:
            cells = []
            for subset in SUBSETS:
                (pa, sa), (pb, sb) = (m.estimate(arr(m), masks[subset], unit_median) for m in (ours, other))
                v = verdict(sa - sb, higher)
                verdicts[other.name, label, subset] = v
                cells.append(f"{fmt(pa - pb, sa - sb, 1 if unit_median else 3, '+')} *{v}*")
            rows.append(f"| {STYLE[other.name][0]} | {label} | " + " | ".join(cells) + " |")
    return rows, verdicts


def mann_whitney_rows(a_method, b_method, masks):
    """Table rows: per-agent primary scores of a vs. b, all shapes, then decode and prefill (Holm)."""
    tests, rows = [], []
    for subset in SUBSETS:
        a, b = a_method.score[:, masks[subset]].mean(1), b_method.score[:, masks[subset]].mean(1)
        u, p = mannwhitneyu(a, b, alternative="two-sided")
        diff = a_method.estimate(a_method.score, masks[subset])[1] - b_method.estimate(b_method.score, masks[subset])[1]
        tests.append((subset, fmt(a.mean() - b.mean(), diff, 4), u, u / (len(a) * len(b)), p))
    adjusted = [None] + holm([t[4] for t in tests[1:]])
    for (subset, d, u, eff, p), padj in zip(tests, adjusted):
        rows.append(f"| {subset} | {d} | {u:.0f} | {eff:.3f} | {p:.4f} | {'–' if padj is None else f'{padj:.4f}'} |")
    return rows


def plot(methods, masks, path):
    # Drawn near its printed size (a two-column page's full text width), so the text stays legible.
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.6), sharey=True)
    x = np.arange(1, BUDGET + 1)
    for ax, subset in zip(axes, SUBSETS):
        for n, m in methods.items():
            label, color = STYLE[n]
            mean = [m.estimate(m.at(k), masks[subset])[0] for k in x]
            band = np.array([ci(m.estimate(m.at(k), masks[subset])[1]) for k in x])
            style = "-" if n.startswith("ppo") else "--"
            ax.plot(x, mean, style, color=color, lw=1.2, label=label)
            ax.fill_between(x, band[:, 0], band[:, 1], color=color, alpha=0.15, lw=0)
        ax.set_title(f"{subset} shapes", loc="left", fontsize=9)
        ax.set_xlabel("measurements", fontsize=8)
        ax.set_xlim(1, BUDGET)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("best found / exhaustive best", fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=7,
               columnspacing=1.2, handlelength=2.2)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(path, dpi=300)


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    if split not in ("test", "validation"):
        sys.exit(__doc__)
    table = load_table(ROOT / "data" / "full", allow_test=split == "test")
    methods, shapes, masks = load(split, table, np.random.default_rng(0))
    out = ROOT / "results" / "evaluation" / split
    out.mkdir(parents=True, exist_ok=True)
    text = report(split, methods, shapes, masks)
    (out / "summary.md").write_text(text)
    plot(methods, masks, out / "curves.png")
    print(text + f"\nwrote {out / 'summary.md'} and {out / 'curves.png'}")


if __name__ == "__main__":
    main()
