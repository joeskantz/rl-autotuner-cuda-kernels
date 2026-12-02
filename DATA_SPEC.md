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
| `ms_mean, ms_std, n_reps, gflops` | from the timing pass |
| `ncu_occupancy_pct` | `sm__warps_active.avg.pct_of_peak_sustained_active` |
| `ncu_dram_pct` | `dram__throughput.avg.pct_of_peak_sustained_elapsed` |
| `ncu_sm_pct` | `sm__throughput.avg.pct_of_peak_sustained_elapsed` |
| `ncu_smem_bank_conflicts` | `l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum` |
| `ncu_l2_hit_pct` | `lts__t_sector_hit_rate.pct` |
| `ncu_stall_long_scoreboard` | `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio` |
| `ncu_duration_us` | `gpu__time_duration.sum` (a counter only; use `ms_mean` for throughput and reward) |

**Note:** the `ncu_*` counters are tentative. The final list will be fixed after the pilot, based only on data quality (for example, dropping a counter that never varies or duplicates another), not on agent results, and before the full table is collected. This set takes 10 `ncu` replay passes: the GPU has a limited number of hardware counter registers, so they can't all be counted in a single run. Each pass reruns the kernel to collect a different subset, so the passes are not repeats, and each counter is measured once. The environment uses whichever `ncu_*` columns a table has, so changing the list doesn't change environment code.

**Measurement:** timing and counters come from separate runs, joined on the row key. Timing uses 3 warmups, then `n_reps` timed launches (10), each preceded by an L2 flush. Counters come from one `ncu` process per shape with default settings (which flush caches and lock clocks to base speed). Both passes are run by `scripts/sweep.py`.

**`meta.json`:** GPU, driver, CUDA and `ncu` versions; git commit; date; timing settings; a map from each `ncu_*` column to its `ncu` metric; and `fake: true/false`.

## Python access

The environment and baselines never read the CSVs directly. They go through a small loader, so switching from fake to real data means changing only the path:

```python
table = load_table("data/full")   # or "data/fake"

shape  = Shape(M=1, N=768, K=768)
config = Config(BM=64, BN=64, BK=8, TM=4, TN=4, VEC=0, STAGES=1, SPLITK=1, PAD=0)

m = table.lookup(shape, config)   # one "measurement" = one row of the table
m.ms_mean                         # timing, used for the reward
m.counters["ncu_dram_pct"]        # counters, added to the state (with-counters agents only)

table.configs()                   # every config with a row, used for action masking
table.best(shape)                 # exhaustive best config, for the 90%-of-best metric
```

**Action masking** uses the table's rows, not `valid()`. At each step, an action is allowed if the config it leads to is in `table.configs()`. STOP is always allowed, and stepping past the end of a value list is masked. Because the mask is "has a row", the agent can never reach a config without a measurement. On load, `load_table` checks that the rows match `valid()`'s set, to catch a stale or incomplete table.

## Shapes

These are the standard GEMMs in GPT-2. Attention-score GEMMs are excluded, as they are out of scope for this project (shapes are not fixed with the model architecture, which wouldn't fit well with our project design).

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

**Cost:** about 0.4–0.5 h of `ncu` time per shape and 1–3 h for each LM head prefill, so about 1–1.5 days for all 40 shapes (from `scripts/ncu_cost.sh`).
