# Reproducing the Experiments

Run all commands from the repo root.

## Tested environment

| Component | Version |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti (`sm_120`) |
| NVIDIA driver (Windows) | 616.92 |
| OS | Windows with WSL2, Ubuntu 24.04.3 |
| CUDA toolkit | 13.0 (`nvcc` 13.0.88) |
| Nsight Compute | 2025.3.1 |
| g++ | 13.3.0 |
| GNU Make | 4.3 |
| Python | 3.12.3 (measurement: standard library only; RL and baselines: step 7) |

Timing results depend on the GPU, driver, and toolkit versions.

## 1. Set up the GPU environment

Follow [setup-wsl-windows.md](setup-wsl-windows.md), including its GPU and profiler checks.

## 2. Build and test the kernels

```bash
make test
```

This compiles `bench/test_sgemm.cu` into `build/test_sgemm`, then checks each kernel against cuBLAS on four matrix shapes. A kernel passes if its maximum relative error is below `1e-3`.

The run takes a few seconds and should end with:

```text
ALL PASSED (0 failures)
```

Timings vary between runs. On 4096 x 4096 x 4096, the naive kernel should reach about 9% of cuBLAS throughput. Notice the `%cuBLAS` value for 127 x 257 x 129: this shape is too small to time meaningfully and can show the naive kernel beating cuBLAS. This is expected and can be ignored.

## 3. Check profiling and estimate measurement time

```bash
./scripts/measure/ncu_cost.sh
```

This step does two things:

1. **Checks that profiling works on your machine.** The measurement table needs Nsight Compute (`ncu`) counters for every config. If `ncu` can't read the GPU's performance counters, the script stops and prints `ncu`'s error (usually `ERR_NVGPUCTRPERM`; see the troubleshooting notes in [setup-wsl-windows.md](setup-wsl-windows.md)).
2. **Gives a rough estimate of how long producing the table will take.** It times `ncu` on two GPT-2 shapes (decode and prefill) and scales the cost of one profile up to every valid config of a shape.

The run takes a few minutes. On the tested environment, the output was:

```text
shape                  passes      kernel  per profile  full table
decode 1x50257x768         10     0.76 ms        48 ms       0.3 h
prefill 512x768x3072       10     1.00 ms        66 ms       0.4 h
```

`full table` is the `ncu` time to profile every valid config of that shape. To estimate the whole table, multiply by the number of shapes. Treat the result as a lower bound: the full sweep includes slower configs and larger shapes, and the timing pass and compiling add more. The script prints a key explaining each column. Logs are written to `build/ncu_cost/`.

## 4. Check every kernel variant

```bash
make -j$(nproc) check-variants
```

This generates and compiles every valid kernel config (5,496 variants, listed by `scripts/common/design_space.py`), then checks each one against cuBLAS at every SPLITK value (1, 2, 4, 8) on five small shapes chosen to hit edge cases.

`scripts/measure/gen_variants.py` writes the configs into 64 `.cu` files plus `registry.cu` under `build/gen/`, so `make -j` can compile them in parallel. With 16 cores, compiling takes ~1 minute and the check ~15 seconds. The run should end with:

```text
ALL PASSED (109920 checks, 0 failures)
```

Any failure is printed with its full config and shape.

## 5. Pilot sweep

```bash
python3 -m scripts.measure.sweep
```

This measures every row (5,496 variants x 4 SPLITK values = 21,984) on three training shapes and writes `data/pilot/`: one CSV per shape plus `meta.json`, in the format described in [DATA_SPEC.md](../DATA_SPEC.md). For each shape, it runs two passes and joins their results by row:

1. **Timing pass** (`build/sweep M N K`): for each row, 3 warmup launches, then 10 timed launches, each after an L2 flush. Rows whose launches disagree by more than 5% are timed again. Each row's output is also checked against cuBLAS, and the run stops if any result is wrong.
2. **Counter pass** (`ncu ... build/sweep M N K --profile --rows <file>`): one launch per row, profiled by `ncu` in chunks of 1,100 rows, each in a fresh process. Rows that look slowed by other GPU work are then profiled once more.

Expect about 3 minutes of timing and 50 minutes of `ncu` per shape, so about 2.5 hours in total. Progress is printed one line per chunk, and `ncu`'s own output goes to `build/runs/pilot/<shape>.ncu.log`. Intermediate files (small CSVs) go to `build/runs/pilot/`. If the run is interrupted, rerun the same command: finished steps are skipped. Each shape's last line reports how many rows were re-timed and re-profiled; the same counts are saved in `meta.json`.

To check the pipeline in about a minute first, measure a subset of variants into a scratch table:

```bash
python3 -m scripts.measure.sweep --table test --every 200
```

Then check the table's quality:

```bash
python3 -m scripts.measure.check_table pilot
```

This prints one line per shape (rows re-timed, rows still noisy, best config, rows within 90% of the best) and flags problems. `FAIL` means the table is wrong (missing rows, empty values, impossible counter values) and the script exits with an error; `WARN` means more noise than usual.

## 6. Full measurement table

```bash
python3 -m scripts.measure.sweep --table full
python3 -m scripts.measure.check_table full
```

This measures all 40 shapes in [DATA_SPEC.md](../DATA_SPEC.md) (listed in `scripts/common/shapes.py`) into `data/full/`, the same way as the pilot. Training shapes go first, then test shapes, then the four LM head prefill shapes, which are the slowest. Each shape's CSV is written as soon as it finishes.

Expect about 35 hours in total: about 45-50 minutes per shape, and 1.25-2 hours for each LM head prefill shape. It can run over several sittings. Stop with `Ctrl-C` and rerun the same command to continue; finished steps are skipped, and `meta.json` is rewritten with every shape's counts when the run completes. Other GPU work (the Windows desktop shares the GPU on WSL2) adds timing noise, so run it with the desktop idle, for example overnight in `tmux`. Run `check_table.py` after each sitting.

## 7. Python environment (RL training and baselines)

Needs [uv](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`). From the repo root:

```bash
uv sync
uv run python -m unittest discover -s scripts -t .
```

`uv sync` creates `.venv/` with the Python version in `.python-version` (3.12) and the exact package versions in `uv.lock`. Run the RL and baseline scripts from the repo root as modules, e.g. `uv run python -m scripts.ppo.train_ppo`.

Training runs on the CPU. On Linux, `pyproject.toml` installs PyTorch's CPU-only build, so the venv has no CUDA libraries and does not interact with the CUDA toolkit from step 1. The measurement scripts (steps 5–6) use only the Python standard library and don't need this environment.

## 8. PPO: learning curve, grid, final runs

The protocol is in [TUNING_SPEC.md](../TUNING_SPEC.md) (decisions 8–10). `launch.py` runs a phase as 10 parallel `train_ppo.py` processes (`--jobs` to change), writes each run to `build/ppo/<phase>/<setting>/s<seed>/`, and skips finished runs, so an interrupted phase resumes when rerun. Times below are for the 16-thread desktop. Watch training with `uv run tensorboard --logdir build/ppo`.

```bash
# Learning curve: default setting (λ 0.01, 64x64), 5 tuning seeds x counters on/off, 3M steps (~40 min)
uv run python -m scripts.ppo.launch curve --timesteps 3000000
uv run python -m scripts.ppo.collect curve > results/ppo_curve.txt   # pick N where the score levels off: 500k

# Grid: λ {0, 0.001, 0.003, 0.01, 0.03} x network {64x64, 256x256} x 5 seeds x 2 conditions (~1.5 h)
uv run python -m scripts.ppo.launch grid --timesteps 500000
uv run python -m scripts.ppo.collect validation      # results/validation/ppo_*.json + ranking; best per condition

# Final: 30 final seeds per condition with its chosen setting, trained on all 30 training shapes (~45 min)
uv run python -m scripts.ppo.launch final --timesteps 500000 --counters on --lam 0.003 --net-arch 256 256
uv run python -m scripts.ppo.launch final --timesteps 500000 --counters off --lam 0.003 --net-arch 64 64
uv run python -m scripts.ppo.collect test            # once: results/test/ppo_*.json
```

## 9. Baselines

Each baseline chooses its setting on the validation shapes, then runs once on the test shapes with the chosen setting. All are deterministic for a given seed, and each takes seconds to minutes.

```bash
uv run python -m scripts.baselines.random_search
uv run python -m scripts.baselines.hill_climbing     # restart grid 0 / 10 / 25
uv run python -m scripts.baselines.bayes_opt         # 12 settings (~6 min)
uv run python -m scripts.baselines.portfolio

uv run python -m scripts.baselines.random_search --split test
uv run python -m scripts.baselines.hill_climbing --split test --restart-after 0
uv run python -m scripts.baselines.bayes_opt --split test --initial-samples 5 --length-scale 1.0
uv run python -m scripts.baselines.portfolio --split test
```

## 10. Evaluation

```bash
uv run python -m scripts.tuning.evaluate              # test split: all six methods
uv run python -m scripts.tuning.evaluate validation   # each method's best validation setting
```

Writes `results/evaluation/<split>/summary.md` (summary tables with bootstrap CIs, per-shape table, question 1 tests, question 2 comparisons and proposal tiers) and `curves.png`.

## 11. Extensions (added after the main evaluation)

Rules in [TUNING_SPEC.md](../TUNING_SPEC.md), "Extensions". Neighbor bits (counters off only):

```bash
uv run python -m scripts.ppo.launch grid --timesteps 500000 --counters off --neighbor-bits   # 50 runs
uv run python -m scripts.ppo.collect validation      # adds results/validation/ppo_nocounters-bits-*.json
uv run python -m scripts.ppo.launch final --timesteps 500000 --counters off --neighbor-bits --lam <λ> --net-arch <units>
```

Portfolio-jump hybrid (counters off, neighbor bits implied) and its non-learned control:

```bash
uv run python -m scripts.baselines.portfolio_hill_climbing                 # control, validation (seconds)
uv run python -m scripts.ppo.launch grid --timesteps 500000 --counters off --hybrid          # 50 runs
uv run python -m scripts.ppo.collect validation      # adds results/validation/ppo_nocounters-bits-hybrid-*.json
uv run python -m scripts.ppo.launch final --timesteps 500000 --counters off --hybrid --lam <λ> --net-arch <units>
```

Test, once both extensions' settings are chosen (`collect test` skips methods that already have a test file):

```bash
uv run python -m scripts.ppo.collect test            # results/test/ppo_neighbor_bits.json, ppo_hybrid.json
uv run python -m scripts.baselines.portfolio_hill_climbing --split test
uv run python -m scripts.tuning.evaluate             # adds the extension sections
uv run python -m scripts.tuning.evaluate validation
```

`results/` already holds the committed outputs of steps 8–10. The baseline scripts and `collect test` refuse to overwrite existing results files, so to reproduce into this checkout, delete them first (or pass `--out-dir` to the baseline scripts).
