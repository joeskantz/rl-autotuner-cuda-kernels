# Tuning Spec

How tuning methods (PPO and the baselines: random search, greedy hill climbing, Bayesian optimization, and a portfolio of training-shape winners) use the measurement tables, and how they are compared. The tables themselves (design space, columns, measurement settings, shape lists) are described in [DATA_SPEC.md](DATA_SPEC.md).

## Loading the tables

The environment and baselines never read the CSVs directly. They go through a small loader:

```python
table = load_table("data/full")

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

## Tuning protocol

Rules every method follows, so their results can be compared.

**1. Budget:** 50 measurements per run (one run = one method tuning one shape). Each run has its own `Session(table, shape, budget=50)`.

**2. Start:** every run first measures `DEFAULT_START` = 64x64x8 4x4, VEC 0, STAGES 1, SPLITK 1, PAD 0 (`scripts/tuning/env.py`). That is measurement 1 of the 50. Any further initial samples a method uses (e.g. random points for Bayesian optimization) also come out of the budget.

**3. What a method may see:**
- the results (`gflops`, and the counters for PPO with counters) of configs it has measured through `Session.measure`. Measuring a config again is free and returns the cached result;
- `table.configs()`, the set of configs that exist (the design space).

Nothing else from the table: not `table.best()`, and not the rows of configs it hasn't measured. On real hardware, those would cost a measurement.

Exception: methods that learn from training shapes (PPO and the portfolio baseline) may read the full tables of their training shapes ([Shapes by phase](#shapes-by-phase)), never those of the shapes they are scored on.

**4. Counters:** only PPO with counters sees the `ncu_*` counters. Baselines use throughput only, since the counters are the variable PPO is tested on. (The portfolio is built from training-shape throughput only.)

**5. Target:** throughput is `gflops` (from `ms_median`), as a fraction of the shape's exhaustive best (`table.best(shape)`). The main target is 90% of best; 95% is reported too, since 90% is easy on decode. The exact best isn't used: top configs are within ~1% of each other, about the timing noise.

**6. STOP:** PPO may stop before using the whole budget; baselines always use all 50 (recall: best found is reported so this is generous in favor of the baselines). A stopped run keeps its best-so-far for the remaining measurements, so the metrics compare both fairly.

**7. Shapes:** which shapes each method uses for training, validation and testing is listed in [Shapes by phase](#shapes-by-phase) below.

**8. Seeds:** two disjoint sets, so hyperparameters are never chosen on the runs that are reported (avoids maximization bias). Both, and the per-(seed, shape) generator, are in `scripts/common/seeds.py` (`TUNING_SEEDS`, `FINAL_SEEDS`, `run_rng`).
- **Tuning seeds:** 100–104, five runs per hyperparameter setting, used only on validation shapes (decision 10).
- **Final seeds:** 30 seeds drawn once at random (2026-12-05) and used only for the reported runs: 40717, 66079, 247045, 273890, 286747, 370927, 381603, 445036, 454539, 518996, 520655, 535831, 551372, 560982, 604447, 631625, 670227, 683767, 692202, 715994, 741145, 741462, 767329, 797325, 820073, 883173, 907894, 982291, 986360, 992998.
- Every method uses the same seed list (common random seeds).
- Baselines: seed `s` makes one run per shape, each with its own generator for that (seed, shape) pair, e.g. `random.Random(f"{s}-{shape}")`, so adding or removing a shape doesn't change the other shapes' runs. The portfolio is deterministic: one run per shape.
- PPO: seed `s` trains one agent per condition (counters on and off: 60 final agents). Each agent runs its deterministic policy once per evaluated shape. The two conditions share seed numbers, but their networks have different input sizes, so the runs aren't paired.

**9. PPO only:**
- γ = 0.99 for every step, cache hits included (MaskablePPO uses one γ per step; cache hits give zero reward).
- Episodes are truncated after 4 × budget = 200 steps. A step is one action (e.g. BM+); only steps onto an unmeasured config use a measurement. Revisiting a measured config is free, since the agent often has to pass back through measured configs to reach new ones, but it means an agent could step back and forth forever without spending budget or calling STOP. The cap ends such episodes; 200 leaves room for all 50 measurements plus 150 free moves. PPO treats the cut-off as a time limit, not a real end, and evaluation keeps the run's best-so-far, as after STOP.
- λ (cost per new measurement), network size and timesteps are chosen as in decision 10.

**10. Hyperparameter selection:** fixed before any tuning run, and reported in full.
- PPO grid: λ ∈ {0, 0.001, 0.003, 0.01, 0.03} × network {64×64 (sb3 default), 256×256} = 10 settings. The proposal's two λ values (0.001, 0.01) are both included. Timesteps are fixed first, from one learning curve of the default setting (λ = 0.01, 64×64) on the validation shapes: the point where the validation score stops improving.
- Baselines: each settles its settings the same way (e.g. Bayesian optimization's kernel and initial samples, hill climbing's restarts), on the same validation shapes and tuning seeds.
- Each setting runs once per tuning seed (5 runs). The winner is the setting with the highest primary score ([Evaluation](#evaluation)), averaged over the validation shapes and tuning seeds.
- Report every setting tried and its validation score, including the losing ones, and the number of settings each method tried.
- The reported results come from new runs with the final seeds on the test shapes, so the selection's luck doesn't carry over.

**11. Implementation details** (so results don't depend on hidden choices):
- Observation (`scripts/tuning/env.py`): shape, arithmetic intensity, current and best config (each parameter's index / (number of values − 1)), current and best GFLOP/s (log₂ / 16), measurements remaining, and with counters the current config's counters. Every value is scaled to roughly [0, 1] by fixed formulas; the counter ranges come from the pilot table and hold on the full training table (under 0.2% of values exceed 1).
- No `VecNormalize`: no running observation or reward normalization.
- sb3 `MaskablePPO` defaults apart from the decision 10 choices. `results.json` records the settings actually used.

**Changes from the proposal:** a fixed start config instead of leaving the choice open; one γ for every step instead of discounting cache hits differently; a hard cap of 200 steps per episode; a fourth baseline (the portfolio), since PPO learns from training-shape tables and the other baselines don't; a wider λ grid (the proposal's 0.001 and 0.01, plus 0, 0.003 and 0.03), chosen on validation shapes; throughput from the median of the 10 timed runs instead of the mean (see [DATA_SPEC.md](DATA_SPEC.md)); and a primary score, significance test and bootstrap intervals on top of the proposal's success criteria, which are kept as stated ([Proposal success criteria](#proposal-success-criteria)).

### Results format

One JSON file per method, split and setting, read by a single evaluation script. Write it with `write_results` and `run_record` from `scripts/tuning/results.py`:

```json
{
  "method": "hill_climbing",
  "split": "validation",
  "table": "full",
  "budget": 50,
  "setting": { ... },
  "provenance": { ... },
  "runs": [
    {"shape": "1x1024x1024", "seed": 0,
     "history": [41.2, 88.0, 88.0, ...],
     "configs": ["64x64x8 4x4 v0 p0 st1 s1", ...]}
  ]
}
```

- `method`: `random_search`, `hill_climbing`, `bayes_opt`, `portfolio`, `ppo_counters` or `ppo_no_counters`. `split`: `validation` (tuning seeds) or `test` (final seeds).
- `setting`: the hyperparameters of this file's runs, e.g. `{"lam": 0.01, "net_arch": [64, 64]}`. Validation has one file per setting.
- `history`: `Session.history`, the best `gflops` after each measurement (shorter than 50 if PPO stopped).
- `configs`: the measured configs in order, as `str(config)`. Optional, for debugging.
- `provenance`: from `scripts/common/provenance.py` (git commit, uncommitted changes, package versions).

Metrics are computed from `history` by the evaluation script, never by the methods themselves. The primary score is `primary_score` (or `score_session` for a finished `Session`) in `scripts/tuning/results.py`; use it to choose settings on validation shapes.

### Evaluation

**Primary score:** per run, the mean fraction of best over measurements 1–50 (the normalized area under its best-so-far curve; a run that stopped early keeps its final best for the remaining measurements). It rewards both speed and the final result, and has no infinite values. For a PPO agent, its score is the mean over the shapes it is evaluated on.

**Primary test:** counters on vs. off, a two-sided Mann–Whitney U test on the 30 final agents' primary scores per condition, α = 0.05. Effect size: U / 900, the chance that a counters-on agent beats a counters-off agent (0.5 = no difference). This is the significance test behind question 1 of the [proposal success criteria](#proposal-success-criteria); the 25% criterion there is the effect size it has to show.

**Secondary results** (Holm–Bonferroni correction for the tests among them):
- Measurements to target: per shape, the success rate (runs reaching 90% / 95% of best within 50 measurements) and the median measurements to get there, with runs that never reach it counted as infinite (the median reads "> 50" when fewer than half succeed).
- Curves: mean fraction of best against measurements (1–50).
- Fraction of best after 10, 25 and 50 measurements (the proposal's budgets).
- Decode (M = 1) and prefill (M = 512) reported separately.
- Comparisons between methods are reported with confidence intervals, not tested.

**Confidence intervals:** 95% percentile bootstrap with 10,000 resamples, never standard error. Resample the unit that is independent: for PPO, the agent (one agent covers every shape, so its runs are resampled together); for random baselines, the runs within each shape (stratified by shape). The portfolio is deterministic and has no interval.

### Proposal success criteria

The criteria from the project proposal ("Evaluating Success"), computed as worded. All use the test shapes and final seeds, and are reported overall and for decode and prefill separately.

**Shared definitions:**
- **Measurements to 90%** of one run: `Session.measurements_to(0.9)`, with a run that never reaches 90% counted as 51.
- **Per-agent value:** for a PPO agent, the median of its measurements to 90% over the shapes in question. For a random baseline, the same over the runs that share a seed. "On average" means the mean of these 30 values.
- **Our approach** (question 2): the better PPO condition by primary score, with all 30 final agents. Never the best single agent.
- **Beats / matches** a baseline: the 95% bootstrap interval of the difference lies entirely on our approach's side of 0 (beats), or contains 0 (matches).

**Question 1: do profiler counters help?**
- Success: PPO with counters reaches 90% of best in at least 25% fewer measurements on average, i.e. counters-on average ≤ 0.75 × counters-off average.
- Reported with the bootstrap interval of the ratio and the [primary test](#evaluation) for significance.

**Question 2: how does PPO compare with other tuning methods?**
- **Minimum:** our approach beats random search on average measurements to 90%.
- **Target:** our approach matches or beats Bayesian optimization on fraction of best after 25 and after 50 measurements.
- **Strong:** our approach beats Bayesian optimization on fraction of best after 10 and after 25 measurements, especially on decode shapes.
- Hill climbing and the portfolio are reported the same way. They are not part of the proposal's criteria.

## Shapes by phase

Decision 7 of the [tuning protocol](#tuning-protocol). Width 1024 is the validation set because it copies the test setup: the test width 768 also lies between two training widths and is never trained on. The test shapes are used once, in the final evaluation. The lists are in `scripts/common/shapes.py`: `TUNE_TRAIN_SHAPES` (training while choosing hyperparameters), `VAL_SHAPES`, `TRAIN_SHAPES` (final training) and `TEST_SHAPES`. Shape names are `MxNxK`; decode is M = 1, prefill M = 512 (full table in [DATA_SPEC.md, Shapes](DATA_SPEC.md#shapes)).

### PPO

#### Train

While choosing hyperparameters (λ, γ, network size, timesteps), PPO trains on these 20 shapes. For the final 60 runs, with the hyperparameters fixed, it is retrained on these 20 plus the 10 validation shapes (all 30 training shapes).

- `1x1536x512` (width 512, QKV, decode)
- `512x1536x512` (width 512, QKV, prefill)
- `1x512x512` (width 512, attention output, decode)
- `512x512x512` (width 512, attention output, prefill)
- `1x2048x512` (width 512, MLP up, decode)
- `512x2048x512` (width 512, MLP up, prefill)
- `1x512x2048` (width 512, MLP down, decode)
- `512x512x2048` (width 512, MLP down, prefill)
- `1x50257x512` (width 512, LM head, decode)
- `512x50257x512` (width 512, LM head, prefill)
- `1x3840x1280` (width 1280, QKV, decode)
- `512x3840x1280` (width 1280, QKV, prefill)
- `1x1280x1280` (width 1280, attention output, decode)
- `512x1280x1280` (width 1280, attention output, prefill)
- `1x5120x1280` (width 1280, MLP up, decode)
- `512x5120x1280` (width 1280, MLP up, prefill)
- `1x1280x5120` (width 1280, MLP down, decode)
- `512x1280x5120` (width 1280, MLP down, prefill)
- `1x50257x1280` (width 1280, LM head, decode)
- `512x50257x1280` (width 1280, LM head, prefill)

#### Validation

Hyperparameter choices are scored on these 10 shapes.

- `1x3072x1024` (width 1024, QKV, decode)
- `512x3072x1024` (width 1024, QKV, prefill)
- `1x1024x1024` (width 1024, attention output, decode)
- `512x1024x1024` (width 1024, attention output, prefill)
- `1x4096x1024` (width 1024, MLP up, decode)
- `512x4096x1024` (width 1024, MLP up, prefill)
- `1x1024x4096` (width 1024, MLP down, decode)
- `512x1024x4096` (width 1024, MLP down, prefill)
- `1x50257x1024` (width 1024, LM head, decode)
- `512x50257x1024` (width 1024, LM head, prefill)

#### Test

The final evaluation, run once.

- `1x2304x768` (width 768, QKV, decode)
- `512x2304x768` (width 768, QKV, prefill)
- `1x768x768` (width 768, attention output, decode)
- `512x768x768` (width 768, attention output, prefill)
- `1x3072x768` (width 768, MLP up, decode)
- `512x3072x768` (width 768, MLP up, prefill)
- `1x768x3072` (width 768, MLP down, decode)
- `512x768x3072` (width 768, MLP down, prefill)
- `1x50257x768` (width 768, LM head, decode)
- `512x50257x768` (width 768, LM head, prefill)

### Baselines

#### Train

None for random search, hill climbing and Bayesian optimization: each run starts fresh on one shape, and the 20 width-512 and width-1280 shapes can be used freely for development and debugging.

The portfolio is built from training shapes like PPO: from these 20 shapes while choosing settings, and from all 30 training shapes for the test runs. For each M (decode or prefill), it ranks configs by how many training shapes with that M they reach 90% of best on (ties: higher mean fraction of best), then measures them in that order after the start config.

#### Validation

Settings (e.g. Bayesian optimization's kernel and initial samples, hill climbing's restarts) are chosen by their scores on these 10 shapes, the same as PPO's.

- `1x3072x1024` (width 1024, QKV, decode)
- `512x3072x1024` (width 1024, QKV, prefill)
- `1x1024x1024` (width 1024, attention output, decode)
- `512x1024x1024` (width 1024, attention output, prefill)
- `1x4096x1024` (width 1024, MLP up, decode)
- `512x4096x1024` (width 1024, MLP up, prefill)
- `1x1024x4096` (width 1024, MLP down, decode)
- `512x1024x4096` (width 1024, MLP down, prefill)
- `1x50257x1024` (width 1024, LM head, decode)
- `512x50257x1024` (width 1024, LM head, prefill)

#### Test

The final evaluation, run once, on the same 10 shapes as PPO.

- `1x2304x768` (width 768, QKV, decode)
- `512x2304x768` (width 768, QKV, prefill)
- `1x768x768` (width 768, attention output, decode)
- `512x768x768` (width 768, attention output, prefill)
- `1x3072x768` (width 768, MLP up, decode)
- `512x3072x768` (width 768, MLP up, prefill)
- `1x768x3072` (width 768, MLP down, decode)
- `512x768x3072` (width 768, MLP down, prefill)
- `1x50257x768` (width 768, LM head, decode)
- `512x50257x768` (width 768, LM head, prefill)

#### Random search

Run `uv run python -m scripts.baselines.random_search` for validation. Each run measures the default start and then samples 49 distinct configurations uniformly from the remaining valid configurations using the generator for its seed and shape. Random search has no hyperparameters. The 50 validation runs are written to `results/validation/random_search.json`. Use `--split test` at final evaluation.

#### Greedy hill climbing

From the current config, shuffle the valid one-edit directions using the run's generator and move on the first strict improvement in GFLOP/s. Equal throughput keeps the current config. At a local optimum, restart uniformly at an unmeasured valid config and keep the run's cache and best throughput.

The validation grid for `restart_after` is 0, 10, and 25. Zero allows a climb to continue until a local optimum. A positive value also restarts after that many new measurements in the climb, including its starting config. Run all three settings with `uv run python -m scripts.baselines.hill_climbing`. Each writes one standard JSON file under `results/validation/` and prints its mean primary score over the 10 validation shapes and five tuning seeds. For final evaluation, pass `--split test --restart-after N` with the winning interval (first listed in an exact tie).

#### Bayesian optimization

Run `uv run python -m scripts.baselines.bayes_opt` for the validation grid. The initial design contains 3, 5 or 10 measurements, counting the default start and sampling the others uniformly without replacement. The surrogate is a Gaussian process with a Matérn 5/2 kernel, fixed length scale (0.5, 1.0, 2.0 or 4.0), and diagonal regularization of 1e-6. Inputs are the nine config indices scaled to [0, 1] as in PPO. Targets are log GFLOP/s, standardized during each fit.

After initialization, each measurement maximizes expected improvement over the best observed log GFLOP/s across every unmeasured valid config (no acquisition optimizer is needed for ~22k candidates). Ties go to the first maximum in the run's list of unmeasured configs, so runs are deterministic. Each of the 12 settings writes one validation results file. Select the highest mean primary score, breaking exact ties by smaller initial design and then smaller length scale. Pass the selected values to `--split test --initial-samples N --length-scale L` at final evaluation.

#### Portfolio

Run `uv run python -m scripts.baselines.portfolio` to build the decode and prefill rankings on the 20 tuning-training shapes and write ten deterministic runs to `results/validation/portfolio.json`. Exact ties on both target hits and mean fraction of best use ascending config tuple order. Each run measures the default start once, then the first 49 other configs in its ranking. Use `--split test` at final evaluation to rebuild the rankings on all 30 training shapes.

## Extensions (added after the main evaluation)

Two PPO variants added on 2026-12-09, after the main test evaluation (`results/evaluation/test/`, commit `1ae0c8e`). They are reported separately from questions 1 and 2, as experiments added later. The test shapes were already used once by every main method, so these rules keep the extensions from being shaped by test results:

- **Motivation from validation only.** The validation results already showed the portfolio ahead of PPO (0.951 vs. 0.921), and PPO stopping after ~9 measurements.
- **Same protocol** as the main PPO runs (rules 1–11 above): budget 50, `DEFAULT_START` as measurement 1, the λ × network grid on the tuning seeds and validation shapes, selection by primary score, 30 final seeds trained on all 30 training shapes, 500k timesteps (from the main learning curve; not rerun).
- **Counters off only.** Counters made no difference (question 1), and counters off was the better condition.
- **Test last.** Both extensions' settings are chosen on validation before either runs on the test shapes. Then each runs on test once (`collect test` skips methods that already have a test file).

### Extension 1: neighbor bits (`ppo_neighbor_bits`)

The no-counters state plus 16 values: for each move action, 1 if the config it leads to was already measured in this episode (moving there is a free cache hit), else 0 (`TuningEnv(neighbor_bits=True)`, `train_ppo.py --neighbor-bits`). It tests whether PPO is held back by missing memory within an episode (the state doesn't say which moves are free), a cheap stand-in for a recurrent policy. Compared with `ppo_no_counters` by Mann–Whitney U on per-agent primary scores, as in question 1 (`evaluate.py`, "Extension: neighbor bits").

### Extension 2: portfolio-jump hybrid (`ppo_hybrid`)

Fixed before extension 1's validation results, so they can't influence it (implemented in `scripts/tuning/hybrid_env.py`, `train_ppo.py --hybrid`):

- Actions: the 17 above plus **JUMP**, which measures the next portfolio candidate not yet measured this episode (masked once the list runs out). A candidate the agent already reached by local moves is skipped, so a JUMP always uses one measurement. Local moves continue from wherever the agent is, including a config it jumped to. Same reward as PPO.
- State: extension 1's (neighbor bits included whatever their result), plus `jump_rank`: the ranking position of the candidate the next JUMP would measure, / 50, capped at 1. It says how deep into the ranking the agent has gone. (Added while implementing, before any hybrid run.)
- Rankings: `build_rankings` on the method's training shapes. During training, each training shape's ranking leaves out that shape itself (leave one shape out), so its candidates never come from its own table; the shapes it is scored on (validation, test) rank on all training shapes, as for the portfolio baseline. (Changed before any hybrid run from leaving out the shape's whole width: in the validation grid that ranks width 512 on width 1280 alone and vice versa, so the top candidate reached 0.849 of best in training against 0.924 on the validation shapes; leaving one shape out gives 0.902, still below 0.924. In the final runs the two rules differ little, 0.891 vs. 0.900.)
- **No fallback:** when the agent stops, the run ends (as for PPO); the remaining budget isn't filled in afterwards.
- Control (no learning, `ppo_hybrid`'s bar; `scripts/baselines/portfolio_hill_climbing.py`, method `portfolio_hill_climbing`): the portfolio's first k = 5 candidates, then steepest-ascent hill climbing from the best (measure every one-move neighbor, in action order, move to the best, stop when none improves). It has no portfolio tail either. k = 5 was picked from 3 / 5 / 10 in the preliminary validation analysis; the committed script scores 0.9580 on validation, against 0.951 for the portfolio. The hybrid shows that PPO adds something only if it beats this control.
- Evaluation: `evaluate.py`, "Extension: portfolio-jump hybrid": hybrid − control, − portfolio and − PPO + neighbor bits, on the primary score and the question 2 metrics, with bootstrap intervals. The control and the portfolio stay out of questions 1 and 2.
