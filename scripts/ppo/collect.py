"""Turn launch.py's runs into results (TUNING_SPEC.md, "Results format").

  uv run python -m scripts.ppo.collect curve        # validation score vs. timesteps, over seeds
  uv run python -m scripts.ppo.collect validation   # results/validation/ppo_*.json and the ranking
  uv run python -m scripts.ppo.collect test         # final models on the test shapes: once per method

Settings missing some of their seeds are skipped (curve, validation) or refused (test). test
evaluates each method in build/ppo/final/ that has no results/test/ file yet, and skips the rest,
so a method added later (e.g. ppo_neighbor_bits, ppo_hybrid) never reruns the earlier ones.
"""

import json
import statistics
import sys
from collections import defaultdict

from scripts.common.seeds import FINAL_SEEDS, TUNING_SEEDS
from scripts.common.shapes import TEST_SHAPES, TRAIN_SHAPES
from scripts.ppo.train_ppo import PACKAGES
from scripts.tuning.results import primary_score, read_results, run_record, write_results
from scripts.tuning.table import ROOT, load_table

SHAPES = {str(s): s for s in TRAIN_SHAPES + TEST_SHAPES}


def load(phase, seeds):
    """{setting name: [results.json dicts]} for each complete setting under build/ppo/<phase>/."""
    groups = defaultdict(list)
    for path in sorted((ROOT / "build" / "ppo" / phase).glob("*/s*/results.json")):
        groups[path.parent.parent.name].append(json.loads(path.read_text()) | {"dir": path.parent})
    for name, runs in list(groups.items()):
        if sorted(r["options"]["seed"] for r in runs) != sorted(seeds):
            print(f"skipping {name}: {len(runs)} of {len(seeds)} seeds", file=sys.stderr)
            del groups[name]
    return groups


def method(runs):
    setting = runs[0]["setting"]
    if setting.get("hybrid"):
        return "ppo_hybrid"
    if setting.get("neighbor_bits"):
        return "ppo_neighbor_bits"
    return "ppo_counters" if setting["counters"] else "ppo_no_counters"


def score(record, table):
    return primary_score(record["history"], table.best_gflops(SHAPES[record["shape"]]))


def curve():
    for name, runs in sorted(load("curve", TUNING_SEEDS).items()):
        by_step = defaultdict(list)
        for r in runs:
            for point in r["curve"]:
                by_step[point["timesteps"]].append(point["score"])
        print(f"\n{name}\n{'timesteps':>10s} {'mean':>7s} {'min':>7s} {'max':>7s}")
        for step, s in sorted(by_step.items()):
            print(f"{step:10,d} {statistics.mean(s):7.4f} {min(s):7.4f} {max(s):7.4f}")


def validation():
    table = load_table(ROOT / "data" / "full")
    rows, written = [], 0
    for name, runs in load("grid", TUNING_SEEDS).items():
        records = [rec for r in runs for rec in r["runs"]]
        path = ROOT / "results" / "validation" / f"ppo_{name}.json"
        # Rewrite only if the runs changed: rewriting stamps a new date and commit in the provenance
        if not path.exists() or read_results(path)["runs"] != records:
            write_results(path, method(runs), "validation", records, setting=runs[0]["setting"],
                          packages=PACKAGES, force=True)
            written += 1
        by_m = [statistics.mean(score(r, table) for r in records if SHAPES[r["shape"]].M == M) for M in (1, 512)]
        rows.append((method(runs), statistics.mean(score(r, table) for r in records), *by_m, name))
    print(f"{'setting':40s} {'score':>7s} {'decode':>7s} {'prefill':>7s}")
    for _, mean, decode, prefill, name in sorted(rows, reverse=True):
        print(f"{name:40s} {mean:7.4f} {decode:7.4f} {prefill:7.4f}")
    print(f"{len(rows)} settings, {written} files written to results/validation/ (the rest unchanged); "
          f"pick the best per method")


def test():
    from sb3_contrib import MaskablePPO  # slow import, only needed here

    from scripts.ppo.train_ppo import run_episode
    from scripts.tuning.gym_env import GymTuningEnv
    from scripts.tuning.hybrid_env import shape_rankings

    groups = load("final", FINAL_SEEDS)
    by_method = defaultdict(list)
    for runs in groups.values():
        by_method[method(runs)].append(runs)
    paths = {m: ROOT / "results" / "test" / f"{m}.json" for m in by_method}
    for m in sorted(by_method):
        if paths[m].exists():
            print(f"skipping {m}: {paths[m]} exists (the test shapes are evaluated once per method)")
            del by_method[m]
    if not by_method:
        sys.exit("nothing to evaluate")
    if any(len(v) > 1 for v in by_method.values()):
        sys.exit(f"need one complete setting per method in build/ppo/final/, have: {sorted(groups)}")
    table = load_table(ROOT / "data" / "full", allow_test=True)
    for m, (runs,) in by_method.items():
        setting, records = runs[0]["setting"], []
        # the hybrid ranks the test shapes on all training shapes, like the portfolio baseline
        rankings = shape_rankings(table, TRAIN_SHAPES, TEST_SHAPES) if setting.get("hybrid") else None
        env = GymTuningEnv(table, shapes=TEST_SHAPES, counters=setting["counters"], lam=setting["lam"],
                           neighbor_bits=setting.get("neighbor_bits", False), rankings=rankings)
        for r in sorted(runs, key=lambda r: FINAL_SEEDS.index(r["options"]["seed"])):
            model = MaskablePPO.load(r["dir"] / "model.zip", device="cpu")
            for shape in TEST_SHAPES:
                s, end = run_episode(model, env, shape)
                records.append(run_record(s, r["options"]["seed"]) | {"end": end})
        write_results(paths[m], m, "test", records, setting=setting, packages=PACKAGES)
        print(f"{paths[m]}: {len(records)} runs, mean primary score "
              f"{statistics.mean(score(r, table) for r in records):.4f}")


if __name__ == "__main__":
    phases = {"curve": curve, "validation": validation, "test": test}
    if len(sys.argv) != 2 or sys.argv[1] not in phases:
        sys.exit(__doc__)
    phases[sys.argv[1]]()
