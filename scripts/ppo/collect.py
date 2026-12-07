"""Turn launch.py's runs into results (TUNING_SPEC.md, "Results format").

  uv run python -m scripts.ppo.collect curve        # validation score vs. timesteps, over seeds
  uv run python -m scripts.ppo.collect validation   # results/validation/ppo_*.json and the ranking
  uv run python -m scripts.ppo.collect test         # final models on the test shapes: run once

Settings missing some of their seeds are skipped (curve, validation) or refused (test).
"""

import json
import statistics
import sys
from collections import defaultdict

from scripts.common.seeds import FINAL_SEEDS, TUNING_SEEDS
from scripts.common.shapes import TEST_SHAPES, TRAIN_SHAPES
from scripts.ppo.train_ppo import PACKAGES
from scripts.tuning.results import primary_score, run_record, write_results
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
    return "ppo_counters" if runs[0]["setting"]["counters"] else "ppo_no_counters"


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
    rows = []
    for name, runs in load("grid", TUNING_SEEDS).items():
        records = [rec for r in runs for rec in r["runs"]]
        write_results(ROOT / "results" / "validation" / f"ppo_{name}.json", method(runs), "validation",
                      records, setting=runs[0]["setting"], packages=PACKAGES, force=True)
        by_m = [statistics.mean(score(r, table) for r in records if SHAPES[r["shape"]].M == M) for M in (1, 512)]
        rows.append((method(runs), statistics.mean(score(r, table) for r in records), *by_m, name))
    print(f"{'setting':40s} {'score':>7s} {'decode':>7s} {'prefill':>7s}")
    for _, mean, decode, prefill, name in sorted(rows, reverse=True):
        print(f"{name:40s} {mean:7.4f} {decode:7.4f} {prefill:7.4f}")
    print(f"wrote {len(rows)} files to results/validation/; pick the best per condition")


def test():
    from sb3_contrib import MaskablePPO  # slow import, only needed here

    from scripts.ppo.train_ppo import run_episode
    from scripts.tuning.gym_env import GymTuningEnv

    groups = load("final", FINAL_SEEDS)
    by_method = defaultdict(list)
    for runs in groups.values():
        by_method[method(runs)].append(runs)
    if sorted(by_method) != ["ppo_counters", "ppo_no_counters"] or any(len(v) > 1 for v in by_method.values()):
        sys.exit(f"need one complete setting per condition in build/ppo/final/, have: {sorted(groups)}")
    paths = {m: ROOT / "results" / "test" / f"{m}.json" for m in by_method}
    if any(p.exists() for p in paths.values()):
        sys.exit("results/test/ppo_*.json exist: the test shapes are evaluated once")
    table = load_table(ROOT / "data" / "full", allow_test=True)
    for m, (runs,) in by_method.items():
        setting, records = runs[0]["setting"], []
        env = GymTuningEnv(table, shapes=TEST_SHAPES, counters=setting["counters"], lam=setting["lam"])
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
