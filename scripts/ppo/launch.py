"""Run one phase of the PPO protocol (TUNING_SPEC.md, decision 10) as parallel train_ppo.py runs.

  uv run python -m scripts.ppo.launch curve --timesteps 3000000
  uv run python -m scripts.ppo.launch grid --timesteps 1000000
  uv run python -m scripts.ppo.launch final --timesteps 1000000 --counters on --lam 0.01 --net-arch 64 64
  uv run python -m scripts.ppo.launch grid --timesteps 500000 --counters off --neighbor-bits
  uv run python -m scripts.ppo.launch grid --timesteps 500000 --counters off --hybrid

curve (the default setting, to choose the timesteps) and grid (λ × network) train on
TUNE_TRAIN_SHAPES with the tuning seeds and score VAL_SHAPES every 100k steps, for both
conditions unless --counters says otherwise. final trains one setting on TRAIN_SHAPES with the
final seeds, without evaluation. --neighbor-bits (counters off only) adds the neighbor bits to the
state (env.py): a separate method with its own grid and final setting. --hybrid (counters off
only, neighbor bits implied) is the portfolio-jump hybrid (hybrid_env.py), likewise. Runs go to
build/ppo/<phase>/<setting>/s<seed>/ (output in log.txt); finished runs are skipped, so a
stopped launch resumes.
"""

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from scripts.common.seeds import FINAL_SEEDS, TUNING_SEEDS
from scripts.common.shapes import TRAIN_SHAPES, TUNE_TRAIN_SHAPES, VAL_SHAPES
from scripts.tuning.table import ROOT

LAMS = (0.0, 0.001, 0.003, 0.01, 0.03)
NETS = ((64, 64), (256, 256))
EVAL_EVERY = 100_000


def setting_name(counters, lam, net, timesteps, neighbor_bits=False, hybrid=False):
    return (f"{'counters' if counters else 'nocounters'}{'-bits' if neighbor_bits else ''}{'-hybrid' if hybrid else ''}"
            f"-lam{lam:g}-net{'x'.join(map(str, net))}-t{timesteps}")


def plan(args):
    """[(run folder, train_ppo.py arguments)], larger networks first (they take longest)."""
    if args.phase == "final":
        settings, seeds, train, evaluate = [(args.lam, tuple(args.net_arch))], FINAL_SEEDS, TRAIN_SHAPES, []
    else:
        settings = list(itertools.product(LAMS, NETS)) if args.phase == "grid" else [(0.01, (64, 64))]
        seeds, train, evaluate = TUNING_SEEDS, TUNE_TRAIN_SHAPES, VAL_SHAPES
    conditions = {"on": [True], "off": [False], "both": [True, False]}[args.counters]
    runs = []
    for (lam, net), counters, seed in itertools.product(sorted(settings, key=lambda s: -sum(s[1])), conditions, seeds):
        name = setting_name(counters, lam, net, args.timesteps, args.neighbor_bits, args.hybrid)
        out = ROOT / "build" / "ppo" / args.phase / name / f"s{seed}"
        argv = ["--table", "full", "--seed", str(seed), "--timesteps", str(args.timesteps), "--lam", str(lam),
                "--net-arch", *map(str, net), "--counters" if counters else "--no-counters",
                "--train-shapes", *map(str, train), "--eval-shapes", *map(str, evaluate), "--out", str(out)]
        argv += ["--neighbor-bits"] if args.neighbor_bits else []
        argv += ["--hybrid"] if args.hybrid else []
        runs.append((out, argv + (["--eval-every", str(EVAL_EVERY)] if evaluate else [])))
    return runs


def run(out, argv):
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "log.txt", "w") as log:
        return subprocess.run([sys.executable, "-m", "scripts.ppo.train_ppo", *argv], cwd=ROOT,
                              stdout=log, stderr=subprocess.STDOUT).returncode


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("phase", choices=("curve", "grid", "final"))
    p.add_argument("--timesteps", type=int, required=True)
    p.add_argument("--counters", choices=("on", "off", "both"), default="both")
    p.add_argument("--lam", type=float, help="final: the λ chosen for this condition")
    p.add_argument("--net-arch", nargs="+", type=int, help="final: the network chosen for this condition")
    p.add_argument("--neighbor-bits", action="store_true", help="the neighbor-bits method (counters off only)")
    p.add_argument("--hybrid", action="store_true", help="the portfolio-jump hybrid (counters off; implies --neighbor-bits)")
    p.add_argument("--jobs", type=int, default=10, help="parallel runs (default: 10)")
    args = p.parse_args(argv)
    given = [args.lam is not None, args.net_arch is not None]
    if not all(given) if args.phase == "final" else any(given):
        p.error("--lam and --net-arch are needed for final, and only for final")
    args.neighbor_bits = args.neighbor_bits or args.hybrid  # the hybrid's state has the neighbor bits
    if args.neighbor_bits and args.counters != "off":
        p.error("--neighbor-bits and --hybrid need --counters off")
    if args.phase == "final" and args.counters == "both":
        p.error("final: --counters on or off (each condition has its own chosen setting)")
    return args


def main(argv=None):
    args = parse_args(argv)
    todo = [(out, a) for out, a in plan(args) if not (out / "results.json").exists()]
    print(f"{args.phase}: {len(todo)} runs to do on {args.jobs} processes", flush=True)
    t0, failed = time.time(), 0
    with ThreadPoolExecutor(args.jobs) as pool:
        futures = {pool.submit(run, out, a): out for out, a in todo}
        for i, f in enumerate(as_completed(futures), 1):
            out, name = futures[f], f"{futures[f].parent.name}/{futures[f].name}"
            if f.result():
                failed += 1
                print(f"[{i}/{len(todo)}] FAILED {name}, see {out / 'log.txt'}", flush=True)
            else:
                score = json.loads((out / "results.json").read_text()).get("score")
                print(f"[{i}/{len(todo)}] {name}" + (f": validation score {score:.4f}" if score is not None else ""), flush=True)
    print(f"done in {(time.time() - t0) / 60:.0f} min, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
