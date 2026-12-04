# Data Spec

Table format and shape list specifications. Both kernel development and RL environment need to agree here.

## Design space

| Parameter | Values |
|---|---|
| `BM` | 16, 32, 64, 128 |
| `BN` | 32, 64, 128 |
| `BK` | 8, 16, 32 |
| `TM`, `TN` | 1, 2, 4, 8 |
| `VEC`, `PAD` | 0, 1 |
| `STAGES` | 1, 2, 3 |
| `SPLITK` | 1, 2, 4, 8 (runtime, not compiled) |

The value lists live in one shared file that both the variant generator and the environment read.

**`valid(config)`** is written in Python and decides which configs exist. This is used to determine which variants to compile (i.e. which rows real tables get). It depends only on the config, not the shape, so every shape has the same set of rows. Starting rules:
- `32 ≤ (BM/TM) * (BN/TN) ≤ 1024` threads per block
- shared memory `4 * STAGES * (BM*(BK+p) + BK*(BN+p)) ≤ 101,376` bytes, where `p` is the padding in floats: `p = 4` when `PAD=1` (keeps rows 16-byte aligned for `float4` loads), `p = 0` when `PAD=0`

That gives 5,496 compiled variants and 21,984 rows per shape.

## Table format

```
data/<table-name>/        e.g. fake/, pilot/, full/
  meta.json
  M1_N768_K768.csv        one CSV per shape
```

One row per (shape, config). Every config that `valid()` accepts has a row.

| Columns | Notes |
|---|---|
| `M, N, K` | C = A·B, A is M×K, B is K×N, M = tokens |
| `BM, BN, BK, TM, TN, VEC, STAGES, SPLITK, PAD` | ints; `VEC`, `PAD` are 0/1 |
| `ms_median, ms_mean, ms_std, n_reps, n_tries, gflops` | from the timing pass; `gflops` and the reward use `ms_median` |
| `ncu_occupancy_pct` | `sm__warps_active.avg.pct_of_peak_sustained_active` |
| `ncu_sm_pct` | `sm__throughput.avg.pct_of_peak_sustained_elapsed` |
| `ncu_smem_bank_conflicts` | `l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum` |
| `ncu_l2_hit_pct` | `100 * hit / (hit + miss)`, from `lts__t_sectors_lookup_hit.sum` and `lts__t_sectors_lookup_miss.sum` |
| `ncu_l1_to_l2_sectors` | `lts__t_sectors_srcunit_tex.sum` (32-byte sectors read and written by the kernel's global loads and stores) |
| `ncu_stall_long_scoreboard` | `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio` |
| `ncu_duration_us` | `gpu__time_duration.sum` (for checks only: not in the state, and not used for throughput or reward) |

**Counter choice:** fixed after the pilot, based only on data quality (how well a counter repeats between runs, whether it varies with the config, whether it duplicates the timing), not on agent results.
- `ncu_dram_pct` was dropped. It is close to bytes ÷ time, so it mostly repeats the timing (rank correlation −0.90 to −1.00 with time), and DRAM traffic barely repeats between runs: the 48 MB L2 holds these shapes' whole working set, so traffic depends on when the cache writes back. Raw `dram__bytes.sum` is no better (the config explains only ~40% of its variation).
- `ncu_l1_to_l2_sectors` replaces it as the memory counter. It measures how much the tiling re-reads memory, repeats almost exactly between runs, and varies 5–49× across configs on prefill shapes.
- `ncu_l2_hit_pct` is computed from raw hit and miss counts: `ncu`'s own `lts__t_sector_hit_rate.pct` reached 153% on this GPU.
- `ncu_sm_pct` alone needs 9 of the 10 passes (about 30% of `ncu` time) but is kept: it repeats well and reports the busiest SM unit, which no cheaper counter does.

The set takes 10 `ncu` replay passes: the GPU has a limited number of hardware counter registers, so they can't all be counted in a single run. Each pass reruns the kernel to collect a different subset, so the passes are not repeats, and each counter is measured once. The environment uses whichever `ncu_*` columns a table has, so changing the list doesn't change environment code.

**Measurement:** timing and counters come from separate runs, joined on the row key. Both are run by `scripts/measure/sweep.py`.
- **Timing:** 3 warmups, then `n_reps` timed launches (10), each preceded by an L2 flush. Other GPU work (the Windows desktop shares the GPU) occasionally slows a few launches, so `ms_median` is used rather than the mean, and a row whose launches disagree by more than 5% (std ÷ mean) is timed again, up to `n_tries` = 3; the last try is kept.
- **Counters:** `ncu` with default settings (which flush caches and lock clocks to base speed). Each shape is split into chunks of 1,100 rows, each profiled by a fresh `ncu` process, since one long-running process slows down about 4×. A row whose `ncu_duration_us` is more than 1.25× the usual ratio to `ms_median` for its SPLITK value was likely slowed by other GPU work; it is profiled once more and the faster result kept.

**`meta.json`:** GPU, driver, CUDA and `ncu` versions; git commit; date; timing and `ncu` settings; a map from each `ncu_*` column to its `ncu` metric; per-shape counts of re-timed and re-profiled rows; and `fake: true/false`.

## Python access

The environment and baselines never read the CSVs directly. They go through a small loader, so switching from fake to real data means changing only the path:

```python
table = load_table("data/full")   # or "data/fake"

shape  = Shape(M=1, N=768, K=768)
config = Config(BM=64, BN=64, BK=8, TM=4, TN=4, VEC=0, STAGES=1, SPLITK=1, PAD=0)

m = table.lookup(shape, config)   # one "measurement" = one row of the table
m.ms_median                       # timing, used for the reward
m.counters["ncu_sm_pct"]          # counters, added to the state (with-counters agents only)

table.configs()                   # every config with a row, used for action masking
table.best(shape)                 # exhaustive best config, for the 90%-of-best metric
```

The loader is `scripts/tuning/table.py`. It skips the held-out test shapes unless called with `load_table(path, allow_test=True)`, so `data/full` can be used during development without exposing them. It refuses a table whose rows don't match `valid()` or contain empty values. Measurements are counted by `scripts/tuning/session.py` (budget, cache, metrics), which the RL environment (`scripts/tuning/env.py`) and every baseline share.

**Counters in the state:** every `ncu_*` column except `ncu_duration_us`. Two are raw counts that grow with the shape, so the loader divides them to make shapes comparable: `ncu_smem_bank_conflicts` by the FLOPs (`2·M·N·K`), and `ncu_l1_to_l2_sectors × 32` bytes by the minimum traffic (`4·(M·K + K·N + M·N)` bytes).

**Action masking** uses the table's rows, not `valid()`. At each step, an action is allowed if the config it leads to is in `table.configs()`. STOP is always allowed, and stepping past the end of a value list is masked. Because the mask is "has a row", the agent can never reach a config without a measurement. On load, `load_table` checks that the rows match `valid()`'s set, to catch a stale or incomplete table.

## Shapes

These are the standard GEMMs in GPT-2. Attention-score GEMMs are excluded, as they are out of scope for this project (shapes are not fixed with the model architecture, which wouldn't fit well with our project design).

The lists live in `scripts/common/shapes.py` (`TRAIN_SHAPES`, `TEST_SHAPES`), which both the sweep and the environment import.

**Training shapes:** the same layers at widths 512, 1024 and 1280 (on both sides of GPT-2 small's actual 768), each at M = 1 and M = 512, which makes 30 shapes. No training shape reuses a test shape's (N, K) pair.

| Layer | Width 512 (N × K) | Width 1024 (N × K) | Width 1280 (N × K) |
|---|---|---|---|
| QKV projection | 1536 × 512 | 3072 × 1024 | 3840 × 1280 |
| Attention output | 512 × 512 | 1024 × 1024 | 1280 × 1280 |
| MLP up | 2048 × 512 | 4096 × 1024 | 5120 × 1280 |
| MLP down | 512 × 2048 | 1024 × 4096 | 1280 × 5120 |
| LM head | vocab × 512 | vocab × 1024 | vocab × 1280 |

**Test shapes, held out:** GPT-2 small, each at decode M = 1 and prefill M = 512, which makes 10 shapes. Decode and prefill results are reported separately.

| Layer | N | K |
|---|---|---|
| QKV projection | 2304 | 768 |
| Attention output | 768 | 768 |
| MLP up | 3072 | 768 |
| MLP down | 768 | 3072 |
| LM head | 50257 | 768 |

**Cost:** about 40–45 minutes of `ncu` plus 3–6 minutes of timing per shape (measured in the pilot; `scripts/measure/ncu_cost.sh` underestimated it 3–5×). The LM head prefill shapes run longer kernels: about 1.25 h (width 512) to 2 h (width 1280) each, estimated from a subset of rows. About 35 hours (~1.5 days) for all 40 shapes.
