# Evaluation: test split

- **PPO, counters** (`ppo_counters`): 30 units, setting `{'counters': True, 'lam': 0.003, 'net_arch': [256, 256], 'timesteps': 500000}`
- **PPO, no counters** (`ppo_no_counters`): 30 units, setting `{'counters': False, 'lam': 0.003, 'net_arch': [64, 64], 'timesteps': 500000}`
- **Bayesian opt.** (`bayes_opt`): 30 units, setting `{'initial_samples': 5, 'length_scale': 1.0, 'kernel': 'matern_2.5', 'acquisition': 'expected_improvement', 'candidates': 'all'}`
- **Portfolio** (`portfolio`): deterministic, 1 run per shape, setting `{'target': 0.9}`
- **Hill climbing** (`hill_climbing`): 30 units, setting `{'restart_after': 0}`
- **Random search** (`random_search`): 30 units, setting `{}`

Intervals: 95% percentile bootstrap, 10,000 resamples. Measurements to 90%: mean over units of each unit's median over shapes, never reached = 51.

## Summary: all shapes

| Method | Primary score | Reach 90% | Reach 95% | Measurements to 90% | Best after 10 | after 25 | after 50 |
|---|---|---|---|---|---|---|---|
| Portfolio | 0.948 | 100% | 70% | 2.0 | 0.953 | 0.969 | 0.974 |
| PPO, no counters | 0.902 [0.898, 0.905] | 84% | 71% | 8.0 [7.8, 8.2] | 0.930 [0.922, 0.937] | 0.955 [0.951, 0.959] | 0.955 [0.951, 0.959] |
| PPO, counters | 0.901 [0.891, 0.909] | 84% | 68% | 9.3 [7.7, 11.6] | 0.941 [0.930, 0.951] | 0.954 [0.943, 0.964] | 0.954 [0.943, 0.964] |
| Bayesian opt. | 0.864 [0.858, 0.869] | 92% | 69% | 16.9 [15.0, 18.3] | 0.812 [0.799, 0.823] | 0.923 [0.916, 0.930] | 0.964 [0.961, 0.968] |
| Random search | 0.761 [0.754, 0.769] | 35% | 15% | 50.3 [48.7, 50.9] | 0.709 [0.696, 0.720] | 0.796 [0.787, 0.806] | 0.852 [0.845, 0.860] |
| Hill climbing | 0.722 [0.712, 0.733] | 81% | 55% | 34.2 [31.6, 36.0] | 0.515 [0.500, 0.530] | 0.782 [0.765, 0.799] | 0.943 [0.935, 0.950] |

## Summary: decode shapes

| Method | Primary score | Reach 90% | Reach 95% | Measurements to 90% | Best after 10 | after 25 | after 50 |
|---|---|---|---|---|---|---|---|
| Portfolio | 0.942 | 100% | 60% | 2.0 | 0.944 | 0.964 | 0.965 |
| Bayesian opt. | 0.896 [0.890, 0.901] | 99% | 67% | 10.0 [9.2, 11.4] | 0.903 [0.890, 0.915] | 0.955 [0.948, 0.960] | 0.966 [0.964, 0.969] |
| PPO, no counters | 0.892 [0.888, 0.895] | 97% | 72% | 8.3 [8.2, 8.5] | 0.917 [0.905, 0.928] | 0.965 [0.961, 0.969] | 0.965 [0.961, 0.969] |
| PPO, counters | 0.880 [0.868, 0.891] | 87% | 64% | 11.8 [8.9, 16.1] | 0.927 [0.913, 0.940] | 0.951 [0.936, 0.964] | 0.951 [0.936, 0.964] |
| Random search | 0.811 [0.800, 0.822] | 63% | 29% | 31.5 [28.3, 37.8] | 0.758 [0.740, 0.776] | 0.850 [0.835, 0.865] | 0.905 [0.894, 0.915] |
| Hill climbing | 0.670 [0.654, 0.685] | 83% | 58% | 35.9 [32.4, 38.0] | 0.401 [0.382, 0.421] | 0.731 [0.703, 0.758] | 0.943 [0.933, 0.953] |

## Summary: prefill shapes

| Method | Primary score | Reach 90% | Reach 95% | Measurements to 90% | Best after 10 | after 25 | after 50 |
|---|---|---|---|---|---|---|---|
| Portfolio | 0.954 | 100% | 80% | 3.0 | 0.962 | 0.973 | 0.982 |
| PPO, counters | 0.921 [0.908, 0.931] | 81% | 73% | 9.6 [6.5, 14.0] | 0.955 [0.942, 0.967] | 0.957 [0.943, 0.968] | 0.957 [0.943, 0.968] |
| PPO, no counters | 0.911 [0.905, 0.918] | 72% | 69% | 6.9 [6.8, 7.0] | 0.943 [0.935, 0.950] | 0.945 [0.938, 0.952] | 0.945 [0.938, 0.952] |
| Bayesian opt. | 0.831 [0.822, 0.841] | 86% | 70% | 27.8 [24.9, 31.0] | 0.720 [0.700, 0.740] | 0.892 [0.880, 0.904] | 0.962 [0.956, 0.968] |
| Hill climbing | 0.775 [0.760, 0.789] | 79% | 53% | 34.2 [29.8, 36.1] | 0.628 [0.605, 0.652] | 0.834 [0.812, 0.854] | 0.942 [0.931, 0.952] |
| Random search | 0.712 [0.702, 0.721] | 6% | 1% | 51.0 [50.9, 51.0] | 0.659 [0.643, 0.675] | 0.742 [0.730, 0.755] | 0.799 [0.789, 0.810] |

## Per shape: reach 90% / median measurements to 90% (never reached = infinite)

| Shape | PPO, counters | PPO, no counters | Bayesian opt. | Portfolio | Hill climbing | Random search |
|---|---|---|---|---|---|---|
| `1x2304x768` | 80% / 9.5 | 97% / 8 | 100% / 15 | 100% / 2 | 63% / 41.5 | 30% / >50 |
| `512x2304x768` | 97% / 4 | 100% / 4 | 83% / 35.5 | 100% / 3 | 83% / 24 | 3% / >50 |
| `1x768x768` | 93% / 10 | 93% / 11 | 100% / 9 | 100% / 2 | 83% / 40 | 77% / 29.5 |
| `512x768x768` | 40% / >50 | 13% / >50 | 63% / 37.5 | 100% / 7 | 60% / 44.5 | 7% / >50 |
| `1x3072x768` | 93% / 8 | 100% / 8 | 93% / 12.5 | 100% / 2 | 83% / 29 | 87% / 31.5 |
| `512x3072x768` | 97% / 5 | 100% / 5 | 83% / 27 | 100% / 2 | 93% / 32 | 3% / >50 |
| `1x768x3072` | 70% / 12 | 93% / 11 | 100% / 10 | 100% / 3 | 83% / 39 | 23% / >50 |
| `512x768x3072` | 77% / 7 | 47% / >50 | 100% / 25 | 100% / 4 | 67% / 33.5 | 17% / >50 |
| `1x50257x768` | 97% / 4.5 | 100% / 5 | 100% / 7 | 100% / 2 | 100% / 21 | 100% / 8 |
| `512x50257x768` | 97% / 7 | 100% / 7 | 100% / 13 | 100% / 2 | 93% / 29.5 | 0% / >50 |

## Question 1: do profiler counters help?

Mann–Whitney U (two-sided) on per-agent primary scores, counters on vs. off. Effect size: U / (n₁·n₂), the chance a counters-on agent beats a counters-off agent. Decode and prefill are secondary (Holm–Bonferroni).

| Shapes | Mean score on − off | U | Effect size | p | p (Holm) |
|---|---|---|---|---|---|
| all | -0.0011 [-0.0115, 0.0086] | 544 | 0.604 | 0.1669 | – |
| decode | -0.0116 [-0.0247, -0.0001] | 448 | 0.498 | 0.9823 | 0.9823 |
| prefill | 0.0094 [-0.0046, 0.0217] | 617 | 0.686 | 0.0138 | 0.0277 |

Proposal criterion: counters-on measurements to 90% ≤ 0.75 × counters-off.

| Shapes | Counters on | Counters off | Ratio | Met? |
|---|---|---|---|---|
| all | 9.30 | 8.00 | 1.163 [0.957, 1.448] | no |
| decode | 11.83 | 8.33 | 1.420 [1.063, 1.937] | no |
| prefill | 9.57 | 6.90 | 1.386 [0.942, 2.034] | no |

## Question 2: PPO vs. the baselines

Our approach: **PPO, no counters** (the better PPO condition by primary score), all agents. Cells: our approach − baseline [95% CI]; *beats* / *loses* when the interval excludes 0, else *matches*. Fewer measurements and higher fractions are better.

| Baseline | Metric | all | decode | prefill |
|---|---|---|---|---|
| Bayesian opt. | Measurements to 90% | -8.9 [-10.3, -7.0] *beats* | -1.6 [-3.1, -0.9] *beats* | -20.9 [-24.1, -18.0] *beats* |
| Bayesian opt. | Best after 10 | +0.118 [+0.104, +0.132] *beats* | +0.014 [-0.003, +0.031] *matches* | +0.223 [+0.201, +0.244] *beats* |
| Bayesian opt. | Best after 25 | +0.032 [+0.024, +0.040] *beats* | +0.010 [+0.004, +0.018] *beats* | +0.053 [+0.039, +0.067] *beats* |
| Bayesian opt. | Best after 50 | -0.009 [-0.014, -0.004] *loses* | -0.001 [-0.006, +0.003] *matches* | -0.017 [-0.027, -0.008] *loses* |
| Portfolio | Measurements to 90% | +6.0 [+5.8, +6.2] *loses* | +6.3 [+6.2, +6.5] *loses* | +3.9 [+3.8, +4.0] *loses* |
| Portfolio | Best after 10 | -0.024 [-0.031, -0.016] *loses* | -0.028 [-0.040, -0.017] *loses* | -0.019 [-0.027, -0.012] *loses* |
| Portfolio | Best after 25 | -0.013 [-0.017, -0.010] *loses* | +0.001 [-0.003, +0.004] *matches* | -0.028 [-0.035, -0.021] *loses* |
| Portfolio | Best after 50 | -0.018 [-0.022, -0.015] *loses* | +0.000 [-0.004, +0.004] *matches* | -0.037 [-0.044, -0.030] *loses* |
| Hill climbing | Measurements to 90% | -26.2 [-28.0, -23.6] *beats* | -27.6 [-29.7, -24.1] *beats* | -27.3 [-29.2, -22.9] *beats* |
| Hill climbing | Best after 10 | +0.415 [+0.397, +0.432] *beats* | +0.516 [+0.493, +0.539] *beats* | +0.314 [+0.289, +0.338] *beats* |
| Hill climbing | Best after 25 | +0.173 [+0.155, +0.190] *beats* | +0.234 [+0.207, +0.263] *beats* | +0.111 [+0.090, +0.134] *beats* |
| Hill climbing | Best after 50 | +0.012 [+0.004, +0.021] *beats* | +0.022 [+0.011, +0.033] *beats* | +0.003 [-0.009, +0.017] *matches* |
| Random search | Measurements to 90% | -42.3 [-42.9, -40.7] *beats* | -23.1 [-29.5, -19.9] *beats* | -44.1 [-44.2, -44.0] *beats* |
| Random search | Best after 10 | +0.221 [+0.207, +0.235] *beats* | +0.158 [+0.137, +0.179] *beats* | +0.283 [+0.265, +0.301] *beats* |
| Random search | Best after 25 | +0.159 [+0.149, +0.169] *beats* | +0.115 [+0.100, +0.130] *beats* | +0.203 [+0.189, +0.218] *beats* |
| Random search | Best after 50 | +0.103 [+0.095, +0.112] *beats* | +0.060 [+0.049, +0.071] *beats* | +0.146 [+0.133, +0.159] *beats* |

| Proposal tier (all shapes) | Result |
|---|---|
| Minimum: beats random search on measurements to 90% | met (beats) |
| Target: matches or beats Bayesian optimization after 25 and 50 measurements | not met (beats, loses) |
| Strong: beats Bayesian optimization after 10 and 25 measurements | met (beats, beats) |

Strong tier on decode shapes: after 10 *matches*, after 25 *beats*.
