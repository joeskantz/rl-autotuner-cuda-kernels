# rl-autotuner-cuda-kernels

**📄 [Read the final report (PDF)](report.pdf)**

<a href="report.pdf"><img src="docs/report-preview.png" alt="Page 3 of the final report: hyperparameters (Table 1), the MDP and agent, and the baselines" width="600"></a>

A PPO agent that autotunes a hand-written CUDA GEMM kernel on unseen matrix shapes. It answers two questions:
1. Do Nsight Compute profiler counters in the agent's state help it tune faster, i.e. reach 90% of the best throughput in fewer measurements?
2. How does the PPO agent compare with random search, hill climbing, Bayesian optimization, and a portfolio of configurations that won on the training shapes?

**Two ways to reproduce:**
- **This README** reruns the RL side: PPO training, the baselines, and the evaluation. It uses the measurement tables already committed in `data/` and needs **no GPU**.
- **[docs/reproduce.md](docs/reproduce.md)** runs everything from scratch: it builds the kernels and measures the tables (~35 hours on an NVIDIA RTX 5070Ti), then does the RL side (its steps 7–11 match this README).

## Results

![Best throughput found vs. number of measurements on the 10 held-out test shapes, for every PPO variant and baseline](results/evaluation/test/curves.png)

*Best throughput found, as a fraction of the exhaustive best, against the number of measurements on the 10 held-out test shapes.*

- **Counters did not help.** Agents with profiler counters scored no better than agents without them (p = 0.17) and needed slightly more measurements to reach 90% of the best (9.3 vs. 8.0).
- **PPO vs. baselines.** PPO beat random search and hill climbing, and beat Bayesian optimization after 10 and 25 measurements but not after 50. The non-learned portfolio beat PPO on every metric.
- **Extensions.** Neighbor bits had no effect. A hybrid action that jumps to the next portfolio configuration raised PPO's score from 0.902 to 0.941, just short of portfolio + hill climbing (0.947).

Full numbers: [results/evaluation/test/summary.md](results/evaluation/test/summary.md).

## Setup

You need [uv](https://docs.astral.sh/uv/), which installs Python 3.12 and the pinned packages. Training runs on the CPU. Tested on Ubuntu 24.04 (WSL2).

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # if uv isn't installed
git clone https://github.com/joeskantz/rl-autotuner-cuda-kernels.git
cd rl-autotuner-cuda-kernels
uv sync
uv run python -m unittest discover -s scripts -t .  # ~35 s; ends with OK
```

Run every command from the repo root.

## Quick check (about 1 minute)

```bash
# Evaluate the committed results (~40 s): prints and writes results/evaluation/test/summary.md
uv run python -m scripts.tuning.evaluate

# Train a small PPO agent on 4 training shapes, evaluate it on 2 validation shapes (~20 s)
uv run python -m scripts.ppo.train_ppo --table full --no-counters --timesteps 20000 \
    --train-shapes 1x2048x512 512x2048x512 1x5120x1280 512x5120x1280 \
    --eval-shapes 1x4096x1024 512x4096x1024 --out build/ppo/demo

# Run the portfolio baseline on the validation shapes (~5 s); ends with "validation score 0.951215"
uv run python -m scripts.baselines.portfolio --out-dir build/demo
```

The PPO run ends with a `mean primary score` line, about 0.89 (fraction of the best throughput, averaged over the 50-measurement budget). To run these again, add `--force` to the last two commands.

## Full RL pipeline (about 6 hours with 16 threads)

`results/` holds the committed outputs. The scripts skip or refuse to overwrite existing results, so move them aside first (`git checkout -- results` restores them):

```bash
rm -r results/validation results/test results/ppo_curve.txt
```

Then run, in order:

```bash
# 1. PPO learning curve: picks the training length, 500k steps (~40 min)
uv run python -m scripts.ppo.launch curve --timesteps 3000000
uv run python -m scripts.ppo.collect curve > results/ppo_curve.txt

# 2. PPO and extension grids on the validation shapes (~1.5 h, then ~40 min each)
uv run python -m scripts.ppo.launch grid --timesteps 500000
uv run python -m scripts.ppo.launch grid --timesteps 500000 --counters off --neighbor-bits
uv run python -m scripts.ppo.launch grid --timesteps 500000 --counters off --hybrid
uv run python -m scripts.ppo.collect validation      # ranks every PPO setting by validation score

# 3. Baselines on the validation shapes (BO ~6 min, the rest seconds)
uv run python -m scripts.baselines.random_search
uv run python -m scripts.baselines.hill_climbing
uv run python -m scripts.baselines.bayes_opt
uv run python -m scripts.baselines.portfolio
uv run python -m scripts.baselines.portfolio_hill_climbing

# 4. Final PPO agents, 30 seeds each, with the best setting per method from step 2 (~20-30 min each)
uv run python -m scripts.ppo.launch final --timesteps 500000 --counters on  --lam 0.003 --net-arch 256 256
uv run python -m scripts.ppo.launch final --timesteps 500000 --counters off --lam 0.003 --net-arch 64 64
uv run python -m scripts.ppo.launch final --timesteps 500000 --counters off --neighbor-bits --lam 0.003 --net-arch 64 64
uv run python -m scripts.ppo.launch final --timesteps 500000 --counters off --hybrid --lam 0 --net-arch 256 256

# 5. Test shapes, once per method, with the chosen settings
uv run python -m scripts.ppo.collect test
uv run python -m scripts.baselines.random_search --split test
uv run python -m scripts.baselines.hill_climbing --split test --restart-after 0
uv run python -m scripts.baselines.bayes_opt --split test --initial-samples 5 --length-scale 1.0
uv run python -m scripts.baselines.portfolio --split test
uv run python -m scripts.baselines.portfolio_hill_climbing --split test

# 6. Evaluation: results/evaluation/<split>/summary.md and curves.png
uv run python -m scripts.tuning.evaluate
uv run python -m scripts.tuning.evaluate validation
uv run python -m scripts.tuning.sensitivity          # results/evaluation/validation/sensitivity.md
```

PPO runs go to `build/ppo/<phase>/<setting>/s<seed>/`. `launch` runs 10 at a time (`--jobs` to change), and rerunning a stopped phase resumes it. The baselines are deterministic and reproduce the committed files exactly. PPO runs are seeded, but a different CPU or library build can change their numbers slightly. The protocol (shape split, seeds, how settings are chosen) is in [TUNING_SPEC.md](TUNING_SPEC.md).

## Layout

| Path | Contents |
|---|---|
| `kernels/`, `bench/` | CUDA GEMM kernel and its test harness |
| `scripts/measure/` | Measurement sweep that builds the tables (GPU) |
| `data/` | Measurement tables: `full/` (40 shapes, 21,984 configs each), `pilot/` |
| `scripts/tuning/` | Tuning environment, results format, evaluation |
| `scripts/ppo/` | PPO training (`train_ppo.py`), parallel phases (`launch.py`), results (`collect.py`) |
| `scripts/baselines/` | Random search, hill climbing, Bayesian optimization, portfolio, portfolio + hill climbing |
| `results/` | Validation and test results, evaluation summaries |
| `DATA_SPEC.md`, `TUNING_SPEC.md` | Table format and shapes; experimental protocol |
