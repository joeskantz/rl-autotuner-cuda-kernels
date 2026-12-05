"""Train one MaskablePPO agent, then evaluate it.

  uv run python -m scripts.ppo.train_ppo                  # pilot, counters on, seed 0
  uv run python -m scripts.ppo.train_ppo --no-counters --seed 3 --timesteps 500000
  uv run python -m scripts.ppo.train_ppo --train-shapes 1x4096x1024 512x4096x1024 \\
      --eval-shapes 512x1024x4096 --tag holdout                # evaluate on an unseen shape

Trains on --train-shapes (default: every shape in the table) and evaluates on --eval-shapes
(default: the training shapes). Each evaluated shape is labeled "train" or "held out". The
held-out test shapes (TEST_SHAPES in scripts/common/shapes.py) are never loaded here:
evaluate on them in a separate script, at the very end.

Writes build/ppo/<table>-<counters>-s<seed>[-<tag>]/model.zip and results.json, and refuses
to overwrite an existing results.json without --force. results.json records the options,
the PPO hyperparameters, the code, packages and machine, and the table that was read.

Evaluation, per shape:
- deterministic: the policy's most likely action at every step (one fixed trajectory,
  since the start config and the table are fixed);
- sampled: actions drawn from the policy, over --eval-episodes episodes;
- random search (--reference, on by default): the start config, then random unmeasured
  configs, as a sanity reference.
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

from scripts.common.provenance import provenance
from scripts.common.shapes import TEST_SHAPES, Shape
from scripts.tuning.env import DEFAULT_START
from scripts.tuning.gym_env import GymTuningEnv
from scripts.tuning.session import Session
from scripts.tuning.table import ROOT, load_table

PACKAGES = ("torch", "stable-baselines3", "sb3-contrib", "gymnasium", "numpy")
HYPERPARAMETERS = ("gamma", "gae_lambda", "n_steps", "batch_size", "n_epochs", "learning_rate",
                   "clip_range", "ent_coef", "vf_coef", "max_grad_norm")
REFERENCE_RUNS = 2000


def parse_shape(text):
    """'1x4096x1024' -> Shape(1, 4096, 1024), the format sweep.py --shapes uses."""
    try:
        M, N, K = (int(x) for x in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected MxNxK, e.g. 1x4096x1024, got {text!r}") from None
    return Shape(M, N, K)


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


def random_search(table, shape, budget, rng, others):
    """others: every config except the start, built once by the caller."""
    s = Session(table, shape, budget)
    s.measure(DEFAULT_START)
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


def hyperparameters(model):
    """The PPO settings actually used. Schedules (e.g. clip_range) are given at the start of training."""
    hp = {name: getattr(model, name) for name in HYPERPARAMETERS}
    hp = {name: v(1.0) if callable(v) else v for name, v in hp.items()}
    hp["net_arch"] = model.policy.net_arch
    hp["activation_fn"] = model.policy.activation_fn.__name__
    return hp


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", default="pilot", help="table under data/ (default: pilot)")
    p.add_argument("--train-shapes", nargs="+", type=parse_shape, metavar="MxNxK",
                   help="default: every shape in the table")
    p.add_argument("--eval-shapes", nargs="+", type=parse_shape, metavar="MxNxK",
                   help="default: the training shapes")
    p.add_argument("--counters", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timesteps", type=int, default=200_000)
    p.add_argument("--budget", type=int, default=50)
    p.add_argument("--lam", type=float, default=0.01)
    p.add_argument("--n-envs", type=int, default=1)
    p.add_argument("--eval-episodes", type=int, default=200, help="sampled episodes per shape")
    p.add_argument("--reference", action=argparse.BooleanOptionalAction, default=True,
                   help=f"random-search reference, {REFERENCE_RUNS} runs per shape (default: on)")
    p.add_argument("--tag", help="added to the run name, e.g. to tell shape splits apart")
    p.add_argument("--out", type=Path, help="default: build/ppo/<table>-<counters>-s<seed>[-<tag>]")
    p.add_argument("--force", action="store_true", help="overwrite an existing results.json")
    return p, p.parse_args(argv)


def main(argv=None):
    p, args = parse_args(argv)
    torch.set_num_threads(1)  # one core per run, so many seeds can run side by side
    table = load_table(f"data/{args.table}")

    # Check everything before training, so a mistake costs seconds, not a whole run
    train = list(dict.fromkeys(args.train_shapes or table.shapes()))
    evaluate = list(dict.fromkeys(args.eval_shapes or train))
    for flag, shapes in (("--train-shapes", train), ("--eval-shapes", evaluate)):
        for s in shapes:
            if s in TEST_SHAPES:
                p.error(f"{flag}: {s} is a held-out test shape, never loaded here")
            if s not in table.shapes():
                p.error(f"{flag}: {s} is not in data/{args.table} (it has {' '.join(map(str, table.shapes()))})")
    name = f"{args.table}-{'counters' if args.counters else 'nocounters'}-s{args.seed}"
    name += f"-{args.tag}" if args.tag else ""
    out = (args.out or ROOT / "build" / "ppo" / name).resolve()
    if (out / "results.json").exists() and not args.force:
        p.error(f"{out} already has results.json: use --tag to name this run differently, or --force to overwrite")
    out.mkdir(parents=True, exist_ok=True)

    results = {
        "options": vars(args) | {"train_shapes": [str(s) for s in train],
                                 "eval_shapes": [str(s) for s in evaluate], "out": str(out)},
        "provenance": provenance(ROOT, PACKAGES),  # recorded before training: the code that ran
        "table": {k: table.meta.get(k) for k in ("git_commit", "date", "fake")} | {"path": str(table.path)},
    }

    env_kwargs = dict(budget=args.budget, counters=args.counters, lam=args.lam)
    print(f"{name}: train on {len(train)} shapes, evaluate on {len(evaluate)}, budget {args.budget}, "
          f"lam {args.lam}, {args.timesteps:,} steps")
    vec = make_vec_env(lambda: GymTuningEnv(table, shapes=train, **env_kwargs), n_envs=args.n_envs, seed=args.seed)
    model = MaskablePPO("MlpPolicy", vec, seed=args.seed, device="cpu", verbose=0)
    t0 = time.time()
    model.learn(args.timesteps, progress_bar=False)
    train_s = time.time() - t0
    print(f"trained {model.num_timesteps:,} steps in {train_s:.0f} s ({model.num_timesteps / train_s:,.0f} steps/s)")
    model.save(out / "model")
    results["hyperparameters"] = hyperparameters(model)
    results["training"] = {"timesteps_requested": args.timesteps, "timesteps_trained": model.num_timesteps,
                           "seconds": train_s}

    env = GymTuningEnv(table, shapes=evaluate, **env_kwargs)
    rng = random.Random(args.seed)
    others = [c for c in table.configs() if c != DEFAULT_START]
    results["shapes"] = {}
    print(f"\n{'shape':16s} {'role':8s} {'method':14s} {'reach 90%':>9s} {'reach 95%':>9s} "
          f"{'median to 90%':>13s} {'mean frac':>9s} {'mean used':>9s}")
    for shape in evaluate:
        role = "train" if shape in train else "held out"
        det, end = run_episode(model, env, shape, deterministic=True)
        methods = {
            "ppo determ.": summarize([det]) | {"end": end, "trace": [str(c) for c in det.trace]},
            "ppo sampled": summarize([run_episode(model, env, shape, False)[0] for _ in range(args.eval_episodes)]),
        }
        if args.reference:
            methods["random search"] = summarize(
                [random_search(table, shape, args.budget, rng, others) for _ in range(REFERENCE_RUNS)])
        results["shapes"][str(shape)] = {"role": role, "methods": methods}
        for method, r in methods.items():
            med = "-" if r["median_to_90"] is None else f"{r['median_to_90']:g}"
            print(f"{str(shape):16s} {role:8s} {method:14s} {r['reach_90']:9.0%} {r['reach_95']:9.0%} {med:>13s} "
                  f"{r['mean_fraction_of_best']:9.0%} {r['mean_used']:9.1f}" + (f"  ({end})" if method == "ppo determ." else ""))

    (out / "results.json").write_text(json.dumps(results, indent=1, default=str))
    print(f"\nwrote {out}/")
    return out


if __name__ == "__main__":
    main()
