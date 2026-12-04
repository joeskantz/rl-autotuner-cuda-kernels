"""Train one MaskablePPO agent, then evaluate it on each shape of the table.

  uv run python -m scripts.ppo.train_ppo    # pilot, counters on, seed 0
  uv run python -m scripts.ppo.train_ppo --no-counters --seed 3 --timesteps 500000

Writes build/ppo/<run>/model.zip and results.json. Evaluation, per shape:
- deterministic: the policy's most likely action at every step (one fixed trajectory,
  since the start config and the table are fixed);
- sampled: actions drawn from the policy, over --eval-episodes episodes;
- random search: the start config, then random unmeasured configs (sanity reference).
Each reports the share of runs reaching 90% / 95% of the exhaustive best within the budget.
"""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.env_util import make_vec_env

from scripts.tuning.env import DEFAULT_START
from scripts.tuning.gym_env import GymTuningEnv
from scripts.tuning.session import Session
from scripts.tuning.table import ROOT, load_table


def run_episode(model, env, shape, deterministic):
    """One episode on a shape; returns (session, how it ended)."""
    obs, _ = env.reset(options={"shape": shape})
    while True:
        action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=deterministic)
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            s = env.inner.session
            end = "budget" if s.exhausted else "stop" if terminated else "step cap"
            return s, end


def random_search(table, shape, budget, rng):
    s = Session(table, shape, budget)
    s.measure(DEFAULT_START)
    others = [c for c in table.configs() if c != DEFAULT_START]
    for c in rng.sample(others, budget - 1):
        s.measure(c)
    return s


def summarize(sessions):
    """Share of runs reaching 90% / 95% of best, and median measurements to 90% among those that did."""
    n90 = [s.measurements_to(0.9) for s in sessions]
    reached = [n for n in n90 if n is not None]
    return {
        "runs": len(sessions),
        "reach_90": sum(n is not None for n in n90) / len(sessions),
        "reach_95": sum(s.measurements_to(0.95) is not None for s in sessions) / len(sessions),
        "median_to_90": statistics.median(reached) if reached else None,
        "mean_fraction_of_best": statistics.mean(s.fraction_of_best() for s in sessions),
        "mean_used": statistics.mean(s.used for s in sessions),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", default="pilot", help="table under data/ (default: pilot)")
    p.add_argument("--counters", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timesteps", type=int, default=200_000)
    p.add_argument("--budget", type=int, default=50)
    p.add_argument("--lam", type=float, default=0.01)
    p.add_argument("--n-envs", type=int, default=1)
    p.add_argument("--eval-episodes", type=int, default=200, help="sampled episodes per shape")
    p.add_argument("--out", type=Path, default=None, help="default: build/ppo/<table>-<counters>-s<seed>")
    args = p.parse_args()

    torch.set_num_threads(1)  # one core per run, so many seeds can run side by side
    table = load_table(f"data/{args.table}")
    env_kwargs = dict(budget=args.budget, counters=args.counters, lam=args.lam)
    name = f"{args.table}-{'counters' if args.counters else 'nocounters'}-s{args.seed}"
    out = (args.out or ROOT / "build" / "ppo" / name).resolve()
    out.mkdir(parents=True, exist_ok=True)

    print(f"{name}: {len(table.shapes())} shapes, budget {args.budget}, lam {args.lam}, {args.timesteps:,} steps")
    vec = make_vec_env(lambda: GymTuningEnv(table, **env_kwargs), n_envs=args.n_envs, seed=args.seed)
    model = MaskablePPO("MlpPolicy", vec, seed=args.seed, device="cpu", verbose=0)
    t0 = time.time()
    model.learn(args.timesteps, progress_bar=False)
    train_s = time.time() - t0
    print(f"trained in {train_s:.0f} s ({args.timesteps / train_s:,.0f} steps/s)")
    model.save(out / "model")

    env = GymTuningEnv(table, **env_kwargs)
    rng = random.Random(args.seed)
    results = {"args": {k: str(v) for k, v in vars(args).items()}, "train_seconds": train_s, "shapes": {}}
    print(f"\n{'shape':16s} {'method':14s} {'reach 90%':>9s} {'reach 95%':>9s} {'median to 90%':>13s} {'mean frac':>9s} {'mean used':>9s}")
    for shape in table.shapes():
        det, end = run_episode(model, env, shape, deterministic=True)
        rows = {
            "ppo determ.": summarize([det]),
            "ppo sampled": summarize([run_episode(model, env, shape, False)[0] for _ in range(args.eval_episodes)]),
            "random search": summarize([random_search(table, shape, args.budget, rng) for _ in range(2000)]),
        }
        rows["ppo determ."]["end"] = end
        rows["ppo determ."]["trace"] = [str(c) for c in det.trace]
        results["shapes"][str(shape)] = rows
        for method, r in rows.items():
            med = "-" if r["median_to_90"] is None else f"{r['median_to_90']:g}"
            print(f"{str(shape):16s} {method:14s} {r['reach_90']:9.0%} {r['reach_95']:9.0%} {med:>13s} "
                  f"{r['mean_fraction_of_best']:9.0%} {r['mean_used']:9.1f}" + (f"  ({end})" if method == "ppo determ." else ""))
    (out / "results.json").write_text(json.dumps(results, indent=1))
    print(f"\nwrote {out}/")


if __name__ == "__main__":
    main()
