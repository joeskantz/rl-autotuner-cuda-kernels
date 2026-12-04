"""Data-quality report for a measured table (data/<table>/). Run after each sweep sitting.

  python3 -m scripts.measure.check_table          # data/full
  python3 -m scripts.measure.check_table pilot    # data/pilot

One line per shape, then any problems. FAIL = the table is wrong (missing or extra
rows, empty values, impossible counters); WARN = worth a look (more noise than usual).
Exits with 1 if anything FAILs.
"""

import csv
import json
import math
import statistics
import sys
from pathlib import Path

from scripts.common.design_space import SPLITK_VALUES, all_variants
from scripts.common.shapes import Shape
from scripts.measure.sweep import KEY, MAX_CV, NCU_METRICS, ROOT, SLOW_RATIO, TABLE_SHAPES

CONFIG = KEY[3:]  # every key column except M, N, K
MAX_NOISY = 0.01  # WARN if more than 1% of a shape's rows are still noisy after re-timing
MAX_SLOW = 0.005  # WARN if more than 0.5% still have a high ncu duration / ms_median


def check_shape(path, expected):
    """Returns (summary dict, list of problems)."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    problems = []
    keys = [tuple(int(r[k]) for k in CONFIG) for r in rows]
    if len(set(keys)) != len(keys):
        problems.append(("FAIL", f"{len(keys) - len(set(keys))} duplicate rows"))
    if set(keys) != expected:
        problems.append(("FAIL", f"{len(expected - set(keys))} rows missing, {len(set(keys) - expected)} unexpected"))
    empty = sum(1 for r in rows for v in r.values() if v in ("", "nan", "inf", "-inf"))
    if empty:
        problems.append(("FAIL", f"{empty} empty or non-finite values"))
        return None, problems

    l2 = [float(r["ncu_l2_hit_pct"]) for r in rows]
    if not all(0 <= x <= 100 for x in l2):
        problems.append(("FAIL", f"ncu_l2_hit_pct outside 0-100: {min(l2):.1f}..{max(l2):.1f}"))
    negative = [c for c in NCU_METRICS if any(float(r[c]) < 0 for r in rows)]
    if negative:
        problems.append(("FAIL", f"negative values in {', '.join(negative)}"))

    noisy = sum(float(r["ms_std"]) / float(r["ms_mean"]) > MAX_CV for r in rows)
    if noisy > MAX_NOISY * len(rows):
        problems.append(("WARN", f"{noisy} rows ({100 * noisy / len(rows):.1f}%) still over {MAX_CV:.0%} CV"))

    # same check as sweep.py's re-profile step, after it ran
    ratio = [float(r["ncu_duration_us"]) / 1e3 / float(r["ms_median"]) for r in rows]
    usual = {s: statistics.median(x for x, r in zip(ratio, rows) if int(r["SPLITK"]) == s) for s in SPLITK_VALUES}
    slow = sum(x > SLOW_RATIO * usual[int(r["SPLITK"])] for x, r in zip(ratio, rows))
    if slow > MAX_SLOW * len(rows):
        problems.append(("WARN", f"{slow} rows still have ncu duration > {SLOW_RATIO}x the usual ratio to ms_median"))

    gflops = [float(r["gflops"]) for r in rows]
    best = max(range(len(rows)), key=gflops.__getitem__)
    b = rows[best]
    summary = {
        "rows": len(rows),
        "retimed": sum(int(r["n_tries"]) > 1 for r in rows),
        "noisy": noisy,
        "slow": slow,
        "best_gflops": gflops[best],
        "best": f"{b['BM']}x{b['BN']}x{b['BK']} {b['TM']}x{b['TN']} v{b['VEC']} p{b['PAD']} st{b['STAGES']} s{b['SPLITK']}",
        "near_best": sum(g >= 0.9 * gflops[best] for g in gflops),
        "ratio": "/".join(f"{usual[s]:.2f}" for s in SPLITK_VALUES),
    }
    return summary, problems


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "full"
    table = ROOT / "data" / name
    meta = json.loads((table / "meta.json").read_text()) if (table / "meta.json").exists() else {}
    every = meta.get("every", 1)
    expected = {(v.BM, v.BN, v.BK, v.TM, v.TN, v.VEC, v.STAGES, s, v.PAD)
                for v in all_variants()[::every] for s in SPLITK_VALUES}
    wanted = [str(s) for s in TABLE_SHAPES.get(name, [])] or meta.get("shapes", [])

    def csv_name(shape):
        M, N, K = map(int, shape.split("x"))
        return f"M{M}_N{N}_K{K}.csv"

    found = sorted(table.glob("M*_N*_K*.csv"))
    missing = [s for s in wanted if not (table / csv_name(s)).exists()]
    print(f"data/{name}: {len(found)} shapes measured" + (f", {len(missing)} of {len(wanted)} still to do" if wanted else ""))
    if not meta:
        print("WARN: no meta.json (written when a sweep finishes)")
    elif meta.get("git_dirty"):
        print("WARN: meta.json says the sweep ran with uncommitted changes")

    print(f"\n{'shape':16s} {'rows':>6s} {'retimed':>7s} {'noisy':>6s} {'slow':>5s} {'best GFLOP/s':>12s}  {'best config':30s} {'>=90%':>6s}  ncu/ms by SPLITK")
    failed = False
    for path in found:
        M, N, K = (int(x[1:]) for x in path.stem.split("_"))
        summary, problems = check_shape(path, expected)
        shape = str(Shape(M, N, K))
        if summary:
            s = summary
            print(f"{shape:16s} {s['rows']:6d} {s['retimed']:7d} {s['noisy']:6d} {s['slow']:5d} {s['best_gflops']:12.0f}  "
                  f"{s['best']:30s} {s['near_best']:6d}  {s['ratio']}")
        for level, msg in problems:
            print(f"  {level}: {msg}")
            failed |= level == "FAIL"
    if missing:
        print(f"\nstill to measure: {' '.join(missing)}")
    print("\nFAILED" if failed else "\nno failures")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
