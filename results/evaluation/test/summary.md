# Evaluation: test split

- **PPO, counters** (`ppo_counters`): 30 units, setting `{'counters': True, 'lam': 0.003, 'net_arch': [256, 256], 'timesteps': 500000}`
- **PPO, no counters** (`ppo_no_counters`): 30 units, setting `{'counters': False, 'lam': 0.003, 'net_arch': [64, 64], 'timesteps': 500000}`

Intervals: 95% percentile bootstrap, 10,000 resamples. Measurements to 90%: mean over units of each unit's median over shapes, never reached = 51.

## Summary: all shapes

| Method | Primary score | Reach 90% | Reach 95% | Measurements to 90% | Best after 10 | after 25 | after 50 |
|---|---|---|---|---|---|---|---|
| PPO, no counters | 0.902 [0.898, 0.905] | 84% | 71% | 8.0 [7.8, 8.2] | 0.930 [0.922, 0.937] | 0.955 [0.951, 0.959] | 0.955 [0.951, 0.959] |
| PPO, counters | 0.901 [0.891, 0.909] | 84% | 68% | 9.3 [7.7, 11.6] | 0.941 [0.930, 0.951] | 0.954 [0.943, 0.964] | 0.954 [0.943, 0.964] |

## Summary: decode shapes

| Method | Primary score | Reach 90% | Reach 95% | Measurements to 90% | Best after 10 | after 25 | after 50 |
|---|---|---|---|---|---|---|---|
| PPO, no counters | 0.892 [0.888, 0.895] | 97% | 72% | 8.3 [8.2, 8.5] | 0.917 [0.905, 0.928] | 0.965 [0.961, 0.969] | 0.965 [0.961, 0.969] |
| PPO, counters | 0.880 [0.868, 0.891] | 87% | 64% | 11.8 [8.9, 16.1] | 0.927 [0.913, 0.940] | 0.951 [0.936, 0.964] | 0.951 [0.936, 0.964] |

## Summary: prefill shapes

| Method | Primary score | Reach 90% | Reach 95% | Measurements to 90% | Best after 10 | after 25 | after 50 |
|---|---|---|---|---|---|---|---|
| PPO, counters | 0.921 [0.908, 0.931] | 81% | 73% | 9.6 [6.5, 14.0] | 0.955 [0.942, 0.967] | 0.957 [0.943, 0.968] | 0.957 [0.943, 0.968] |
| PPO, no counters | 0.911 [0.905, 0.918] | 72% | 69% | 6.9 [6.8, 7.0] | 0.943 [0.935, 0.950] | 0.945 [0.938, 0.952] | 0.945 [0.938, 0.952] |

## Per shape: reach 90% / median measurements to 90% (never reached = infinite)

| Shape | PPO, counters | PPO, no counters |
|---|---|---|
| `1x2304x768` | 80% / 9.5 | 97% / 8 |
| `512x2304x768` | 97% / 4 | 100% / 4 |
| `1x768x768` | 93% / 10 | 93% / 11 |
| `512x768x768` | 40% / >50 | 13% / >50 |
| `1x3072x768` | 93% / 8 | 100% / 8 |
| `512x3072x768` | 97% / 5 | 100% / 5 |
| `1x768x3072` | 70% / 12 | 93% / 11 |
| `512x768x3072` | 77% / 7 | 47% / >50 |
| `1x50257x768` | 97% / 4.5 | 100% / 5 |
| `512x50257x768` | 97% / 7 | 100% / 7 |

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

