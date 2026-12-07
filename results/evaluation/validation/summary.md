# Evaluation: validation split

- **PPO, counters** (`ppo_counters`): 5 units, setting `{'counters': True, 'lam': 0.003, 'net_arch': [256, 256], 'timesteps': 500000}`
- **PPO, no counters** (`ppo_no_counters`): 5 units, setting `{'counters': False, 'lam': 0.003, 'net_arch': [64, 64], 'timesteps': 500000}`
- **Bayesian opt.** (`bayes_opt`): 5 units, setting `{'initial_samples': 5, 'length_scale': 1.0, 'kernel': 'matern_2.5', 'acquisition': 'expected_improvement', 'candidates': 'all'}`
- **Portfolio** (`portfolio`): deterministic, 1 run per shape, setting `{'target': 0.9}`
- **Hill climbing** (`hill_climbing`): 5 units, setting `{'restart_after': 0}`
- **Random search** (`random_search`): 5 units, setting `{}`

Intervals: 95% percentile bootstrap, 10,000 resamples. Measurements to 90%: mean over units of each unit's median over shapes, never reached = 51.

## Summary: all shapes

| Method | Primary score | Reach 90% | Reach 95% | Measurements to 90% | Best after 10 | after 25 | after 50 |
|---|---|---|---|---|---|---|---|
| Portfolio | 0.951 | 90% | 80% | 2.0 | 0.958 | 0.964 | 0.981 |
| PPO, no counters | 0.921 [0.916, 0.924] | 98% | 74% | 7.3 [7.0, 7.7] | 0.971 [0.967, 0.975] | 0.972 [0.967, 0.975] | 0.972 [0.967, 0.975] |
| PPO, counters | 0.915 [0.912, 0.918] | 88% | 72% | 7.3 [7.1, 7.5] | 0.963 [0.956, 0.969] | 0.966 [0.962, 0.970] | 0.966 [0.962, 0.970] |
| Bayesian opt. | 0.878 [0.867, 0.889] | 92% | 86% | 12.2 [10.0, 16.4] | 0.825 [0.796, 0.853] | 0.934 [0.922, 0.946] | 0.974 [0.966, 0.981] |
| Random search | 0.781 [0.765, 0.796] | 46% | 22% | 46.4 [38.5, 50.2] | 0.735 [0.706, 0.764] | 0.825 [0.808, 0.843] | 0.857 [0.842, 0.870] |
| Hill climbing | 0.734 [0.713, 0.756] | 96% | 72% | 29.8 [26.2, 34.2] | 0.503 [0.466, 0.541] | 0.792 [0.754, 0.830] | 0.967 [0.961, 0.973] |

## Summary: decode shapes

| Method | Primary score | Reach 90% | Reach 95% | Measurements to 90% | Best after 10 | after 25 | after 50 |
|---|---|---|---|---|---|---|---|
| Portfolio | 0.941 | 80% | 60% | 2.0 | 0.949 | 0.961 | 0.965 |
| Bayesian opt. | 0.919 [0.910, 0.928] | 100% | 92% | 7.2 [6.4, 8.4] | 0.929 [0.889, 0.959] | 0.973 [0.963, 0.980] | 0.981 [0.975, 0.986] |
| PPO, counters | 0.905 [0.898, 0.910] | 96% | 84% | 8.2 [7.6, 8.8] | 0.971 [0.963, 0.979] | 0.972 [0.963, 0.981] | 0.972 [0.963, 0.981] |
| PPO, no counters | 0.904 [0.901, 0.907] | 100% | 76% | 8.4 [8.0, 8.8] | 0.972 [0.967, 0.976] | 0.972 [0.967, 0.976] | 0.972 [0.967, 0.976] |
| Random search | 0.861 [0.838, 0.884] | 88% | 44% | 14.4 [10.4, 22.2] | 0.811 [0.762, 0.861] | 0.913 [0.885, 0.940] | 0.939 [0.917, 0.957] |
| Hill climbing | 0.677 [0.646, 0.710] | 96% | 76% | 32.2 [27.2, 38.2] | 0.388 [0.336, 0.448] | 0.744 [0.680, 0.808] | 0.966 [0.956, 0.975] |

## Summary: prefill shapes

| Method | Primary score | Reach 90% | Reach 95% | Measurements to 90% | Best after 10 | after 25 | after 50 |
|---|---|---|---|---|---|---|---|
| Portfolio | 0.961 | 100% | 100% | 3.0 | 0.967 | 0.967 | 0.997 |
| PPO, no counters | 0.937 [0.926, 0.944] | 96% | 72% | 6.0 | 0.971 [0.959, 0.978] | 0.971 [0.959, 0.978] | 0.971 [0.959, 0.978] |
| PPO, counters | 0.926 [0.917, 0.934] | 80% | 60% | 6.2 [6.0, 6.6] | 0.956 [0.940, 0.968] | 0.960 [0.949, 0.969] | 0.960 [0.949, 0.969] |
| Bayesian opt. | 0.836 [0.816, 0.857] | 84% | 80% | 25.6 [20.6, 32.2] | 0.720 [0.677, 0.764] | 0.896 [0.873, 0.919] | 0.966 [0.951, 0.979] |
| Hill climbing | 0.792 [0.763, 0.820] | 96% | 68% | 29.4 [22.2, 33.6] | 0.617 [0.563, 0.668] | 0.840 [0.800, 0.882] | 0.968 [0.959, 0.977] |
| Random search | 0.700 [0.680, 0.721] | 4% | 0% | 51.0 | 0.658 [0.631, 0.687] | 0.737 [0.715, 0.760] | 0.775 [0.754, 0.794] |

## Per shape: reach 90% / median measurements to 90% (never reached = infinite)

| Shape | PPO, counters | PPO, no counters | Bayesian opt. | Portfolio | Hill climbing | Random search |
|---|---|---|---|---|---|---|
| `1x3072x1024` | 100% / 8 | 100% / 8 | 100% / 10 | 100% / 2 | 100% / 29 | 80% / 14 |
| `512x3072x1024` | 100% / 5 | 100% / 5 | 80% / 41 | 100% / 2 | 100% / 36 | 0% / >50 |
| `1x1024x1024` | 100% / 8 | 100% / 10 | 100% / 8 | 100% / 2 | 100% / 38 | 60% / 43 |
| `512x1024x1024` | 0% / >50 | 80% / 7 | 40% / >50 | 100% / 3 | 80% / 25 | 0% / >50 |
| `1x4096x1024` | 80% / 8 | 100% / 8 | 100% / 10 | 0% / >50 | 80% / 45 | 100% / 19 |
| `512x4096x1024` | 100% / 4 | 100% / 4 | 100% / 19 | 100% / 2 | 100% / 17 | 0% / >50 |
| `1x1024x4096` | 100% / 9 | 100% / 9 | 100% / 7 | 100% / 2 | 100% / 37 | 100% / 17 |
| `512x1024x4096` | 100% / 6 | 100% / 8 | 100% / 27 | 100% / 3 | 100% / 31 | 20% / >50 |
| `1x50257x1024` | 100% / 4 | 100% / 4 | 100% / 5 | 100% / 2 | 100% / 13 | 100% / 5 |
| `512x50257x1024` | 100% / 7 | 100% / 6 | 100% / 12 | 100% / 3 | 100% / 32 | 0% / >50 |

## Question 1: do profiler counters help?

Mann–Whitney U (two-sided) on per-agent primary scores, counters on vs. off. Effect size: U / (n₁·n₂), the chance a counters-on agent beats a counters-off agent. Decode and prefill are secondary (Holm–Bonferroni).

| Shapes | Mean score on − off | U | Effect size | p | p (Holm) |
|---|---|---|---|---|---|
| all | -0.0054 [-0.0103, 0.0005] | 4 | 0.160 | 0.0952 | – |
| decode | 0.0006 [-0.0063, 0.0069] | 16 | 0.640 | 0.5476 | 0.5476 |
| prefill | -0.0113 [-0.0238, 0.0025] | 4 | 0.160 | 0.0952 | 0.1905 |

Proposal criterion: counters-on measurements to 90% ≤ 0.75 × counters-off.

| Shapes | Counters on | Counters off | Ratio | Met? |
|---|---|---|---|---|
| all | 7.30 | 7.30 | 1.000 [0.947, 1.056] | no |
| decode | 8.20 | 8.40 | 0.976 [0.884, 1.073] | no |
| prefill | 6.20 | 6.00 | 1.033 [1.000, 1.100] | no |

## Question 2: PPO vs. the baselines

Our approach: **PPO, no counters** (the better PPO condition by primary score), all agents. Cells: our approach − baseline [95% CI]; *beats* / *loses* when the interval excludes 0, else *matches*. Fewer measurements and higher fractions are better.

| Baseline | Metric | all | decode | prefill |
|---|---|---|---|---|
| Bayesian opt. | Measurements to 90% | -4.9 [-9.1, -2.6] *beats* | +1.2 [+0.0, +2.2] *matches* | -19.6 [-26.2, -14.6] *beats* |
| Bayesian opt. | Best after 10 | +0.147 [+0.119, +0.176] *beats* | +0.042 [+0.012, +0.084] *beats* | +0.251 [+0.205, +0.296] *beats* |
| Bayesian opt. | Best after 25 | +0.037 [+0.024, +0.051] *beats* | -0.001 [-0.010, +0.010] *matches* | +0.075 [+0.050, +0.100] *beats* |
| Bayesian opt. | Best after 50 | -0.002 [-0.011, +0.007] *matches* | -0.009 [-0.016, -0.002] *loses* | +0.005 [-0.013, +0.022] *matches* |
| Portfolio | Measurements to 90% | +5.3 [+5.0, +5.7] *loses* | +6.4 [+6.0, +6.8] *loses* | +3.0 *loses* |
| Portfolio | Best after 10 | +0.014 [+0.009, +0.017] *beats* | +0.023 [+0.018, +0.027] *beats* | +0.004 [-0.008, +0.011] *matches* |
| Portfolio | Best after 25 | +0.007 [+0.003, +0.011] *beats* | +0.011 [+0.006, +0.015] *beats* | +0.004 [-0.008, +0.011] *matches* |
| Portfolio | Best after 50 | -0.010 [-0.014, -0.006] *loses* | +0.007 [+0.002, +0.011] *beats* | -0.027 [-0.039, -0.019] *loses* |
| Hill climbing | Measurements to 90% | -22.5 [-27.0, -18.9] *beats* | -23.8 [-29.8, -18.8] *beats* | -23.4 [-27.6, -16.2] *beats* |
| Hill climbing | Best after 10 | +0.469 [+0.429, +0.506] *beats* | +0.584 [+0.524, +0.635] *beats* | +0.354 [+0.302, +0.409] *beats* |
| Hill climbing | Best after 25 | +0.179 [+0.141, +0.218] *beats* | +0.228 [+0.163, +0.292] *beats* | +0.131 [+0.088, +0.173] *beats* |
| Hill climbing | Best after 50 | +0.005 [-0.003, +0.012] *matches* | +0.006 [-0.004, +0.017] *matches* | +0.003 [-0.012, +0.015] *matches* |
| Random search | Measurements to 90% | -39.1 [-43.0, -31.2] *beats* | -6.0 [-13.8, -2.0] *beats* | -45.0 *beats* |
| Random search | Best after 10 | +0.237 [+0.208, +0.266] *beats* | +0.161 [+0.111, +0.211] *beats* | +0.313 [+0.282, +0.342] *beats* |
| Random search | Best after 25 | +0.146 [+0.128, +0.164] *beats* | +0.059 [+0.031, +0.087] *beats* | +0.233 [+0.209, +0.258] *beats* |
| Random search | Best after 50 | +0.115 [+0.101, +0.130] *beats* | +0.034 [+0.014, +0.055] *beats* | +0.196 [+0.174, +0.219] *beats* |

| Proposal tier (all shapes) | Result |
|---|---|
| Minimum: beats random search on measurements to 90% | met (beats) |
| Target: matches or beats Bayesian optimization after 25 and 50 measurements | met (beats, matches) |
| Strong: beats Bayesian optimization after 10 and 25 measurements | met (beats, beats) |

Strong tier on decode shapes: after 10 *beats*, after 25 *matches*.
