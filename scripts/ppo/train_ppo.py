"""Train one MaskablePPO agent, then run its deterministic policy once on each eval shape.

  uv run python -m scripts.ppo.train_ppo                       # pilot table, counters on, seed 0
  uv run python -m scripts.ppo.train_ppo --table full --no-counters --seed 3 --timesteps 500000 \\
      --train-shapes 1x1536x512 512x1536x512 --eval-shapes 1x3072x1024

Protocol runs go through launch.py and collect.py. Test shapes are never loaded here.

Writes to --out (default build/ppo/<table>-<counters>-s<seed>/): model.zip, TensorBoard logs
in tb/, and results.json (options, setting, PPO hyperparameters, provenance, the deterministic
run on each eval shape in the shared results format, their mean primary score, and with
--eval-every the learning curve).
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure

from scripts.common.provenance import provenance
from scripts.common.shapes import TEST_SHAPES, Shape
from scripts.tuning.gym_env import GymTuningEnv
from scripts.tuning.hybrid_env import shape_rankings
from scripts.tuning.results import run_record, score_session
from scripts.tuning.table import ROOT, load_table

PACKAGES = ("torch", "stable-baselines3", "sb3-contrib", "gymnasium", "numpy")
HYPERPARAMETERS = ("gamma", "gae_lambda", "n_steps", "batch_size", "n_epochs", "learning_rate",
                   "clip_range", "ent_coef", "vf_coef", "max_grad_norm")


def parse_shape(text):
    try:
        M, N, K = (int(x) for x in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected MxNxK, e.g. 1x4096x1024, got {text!r}") from None
    return Shape(M, N, K)


def run_episode(model, env, shape):
    """The deterministic policy's run on a shape; returns (session, how it ended)."""
    obs, _ = env.reset(options={"shape": shape})
    while True:
        action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            s = env.inner.session
            return s, "budget" if s.exhausted else "stop" if terminated else "step cap"


class Logging(BaseCallback):
    """TensorBoard: each training episode's measurements and fraction of best, and every
    `every` timesteps the deterministic policy's mean primary score on the eval shapes
    (scored at the start of a rollout, i.e. after the previous rollout's update)."""

    def __init__(self, table, env, shapes, every):
        super().__init__()
        self.table, self.env, self.shapes, self.every = table, env, shapes, every
        self.curve = []

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.logger.record_mean("rollout/measurements", info["used"])
                self.logger.record_mean("rollout/fraction_of_best",
                                        info["best_gflops"] / self.table.best_gflops(info["shape"]))
        return True

    def _on_rollout_start(self):
        if self.every and self.num_timesteps >= self.every * (len(self.curve) + 1):
            self.score()

    def score(self):
        score = statistics.mean(score_session(run_episode(self.model, self.env, s)[0]) for s in self.shapes)
        self.curve.append({"timesteps": self.num_timesteps, "score": score})
        self.logger.record("eval/score", score)


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", default="pilot", help="table under data/ (default: pilot)")
    p.add_argument("--train-shapes", nargs="+", type=parse_shape, metavar="MxNxK",
                   help="default: every shape in the table")
    p.add_argument("--eval-shapes", nargs="*", type=parse_shape, metavar="MxNxK",
                   help="default: the training shapes; none: no evaluation")
    p.add_argument("--counters", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--neighbor-bits", action="store_true",
                   help="add to the state, per move, whether its config was already measured")
    p.add_argument("--hybrid", action="store_true",
                   help="portfolio-jump hybrid: adds the JUMP action (needs --no-counters --neighbor-bits)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timesteps", type=int, default=200_000)
    p.add_argument("--lam", type=float, default=0.01)
    p.add_argument("--net-arch", nargs="+", type=int, default=[64, 64], metavar="UNITS",
                   help="hidden layers of the policy and value networks (default: 64 64)")
    p.add_argument("--eval-every", type=int, default=0, metavar="STEPS", help="learning curve interval")
    p.add_argument("--out", type=Path)
    p.add_argument("--force", action="store_true", help="overwrite an existing results.json")
    return p, p.parse_args(argv)


def main(argv=None):
    p, args = parse_args(argv)
    torch.set_num_threads(1)  # one core per run, so many seeds can run side by side
    table = load_table(f"data/{args.table}")

    # Check everything before training, so a mistake costs seconds, not a whole run
    train = list(dict.fromkeys(args.train_shapes or table.shapes()))
    evaluate = list(dict.fromkeys(train if args.eval_shapes is None else args.eval_shapes))
    for flag, shapes in (("--train-shapes", train), ("--eval-shapes", evaluate)):
        for s in shapes:
            if s in TEST_SHAPES:
                p.error(f"{flag}: {s} is a held-out test shape, never loaded here")
            if s not in table.shapes():
                p.error(f"{flag}: {s} is not in data/{args.table}")
    if args.eval_every and not evaluate:
        p.error("--eval-every needs eval shapes")
    if args.hybrid and (args.counters or not args.neighbor_bits):
        p.error("--hybrid needs --no-counters --neighbor-bits (TUNING_SPEC.md, \"Extensions\")")
    try:  # the hybrid's rankings: each training shape leaves itself out (hybrid_env.py)
        rankings = shape_rankings(table, train, train + evaluate) if args.hybrid else None
    except ValueError as e:
        p.error(f"--hybrid: {e}")
    out = (args.out or ROOT / "build" / "ppo" / f"{args.table}-{'counters' if args.counters else 'nocounters'}"
           f"{'-bits' if args.neighbor_bits else ''}{'-hybrid' if args.hybrid else ''}-s{args.seed}").resolve()
    if (out / "results.json").exists() and not args.force:
        p.error(f"{out} already has results.json (--force to overwrite)")
    out.mkdir(parents=True, exist_ok=True)

    results = {
        "options": vars(args) | {"train_shapes": [str(s) for s in train],
                                 "eval_shapes": [str(s) for s in evaluate], "out": str(out)},
        "setting": {"counters": args.counters, "lam": args.lam, "net_arch": args.net_arch,
                    "timesteps": args.timesteps} | ({"neighbor_bits": True} if args.neighbor_bits else {})
                   | ({"hybrid": True} if args.hybrid else {}),
        "provenance": provenance(ROOT, PACKAGES),  # recorded before training: the code that ran
        "table": {k: table.meta.get(k) for k in ("git_commit", "date")} | {"path": str(table.path)},
    }

    env_kwargs = dict(counters=args.counters, lam=args.lam, neighbor_bits=args.neighbor_bits, rankings=rankings)
    vec = make_vec_env(lambda: GymTuningEnv(table, shapes=train, **env_kwargs), seed=args.seed)
    model = MaskablePPO("MlpPolicy", vec, seed=args.seed, device="cpu", verbose=0,
                        policy_kwargs={"net_arch": args.net_arch})
    model.set_logger(configure(str(out / "tb"), ["tensorboard"]))
    env = GymTuningEnv(table, shapes=evaluate or train, **env_kwargs)
    logging = Logging(table, env, evaluate, args.eval_every)
    print(f"{out.name}: train on {len(train)} shapes, evaluate on {len(evaluate)}, {args.timesteps:,} steps")
    t0 = time.time()
    model.learn(args.timesteps, callback=logging)
    seconds = time.time() - t0
    print(f"trained {model.num_timesteps:,} steps in {seconds:.0f} s ({model.num_timesteps / seconds:,.0f} steps/s)")
    model.save(out / "model")
    if args.eval_every:  # the final point (the last rollout start came before the last update)
        logging.score()
        model.logger.dump(model.num_timesteps)
        results["curve"] = logging.curve

    hp = {k: getattr(model, k) for k in HYPERPARAMETERS}
    results["hyperparameters"] = {k: v(1.0) if callable(v) else v for k, v in hp.items()} | {
        "net_arch": model.policy.net_arch, "activation_fn": model.policy.activation_fn.__name__}
    results["training"] = {"timesteps": model.num_timesteps, "seconds": seconds}
    results["runs"], scores = [], []
    for shape in evaluate:
        s, end = run_episode(model, env, shape)
        results["runs"].append(run_record(s, args.seed) | {"end": end})
        scores.append(score_session(s))
        print(f"{str(shape):16s} score {scores[-1]:.3f}, 90% after {s.measurements_to(0.9) or '-'}, "
              f"used {s.used} ({end})")
    if scores:
        results["score"] = statistics.mean(scores)
        print(f"mean primary score: {results['score']:.4f}")
    (out / "results.json").write_text(json.dumps(results, indent=1, default=str))
    return out


if __name__ == "__main__":
    main()
