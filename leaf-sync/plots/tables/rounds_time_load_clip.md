## Table 5 - CNN (65%)

|   target_pct |   clients |   beta |   rounds |   round_duration_s | total_time         |   avg_load_mbps | last_eval        | stat_file                                                     |
|-------------:|----------:|-------:|---------:|-------------------:|:-------------------|----------------:|:-----------------|:--------------------------------------------------------------|
|           65 |        20 |    1   |      380 |               3.02 | 19m 8s             |         1399.16 | round 500: 67.2% | ../results_backup/stat/stat_metrics_fedavg_c_20_e_1.csv       |
|           65 |        30 |    1   |      320 |               3.29 | 17m 33s            |         1926.55 | round 500: 69.4% | ../results_backup/stat/stat_metrics_fedavg_c_30_e_1.csv       |
|           65 |        50 |    1   |      280 |               3.63 | 16m 56s            |         2911.41 | round 500: 71.9% | ../results_backup/stat/stat_metrics_fedavg_c_50_e_1.csv       |
|           65 |        20 |    0.9 |      360 |               2.7  | 16m 12s            |         1565.51 | round 500: 67.8% | ../results_backup/stat/stat_metrics_minibatch_c_20_mb_0.9.csv |
|           65 |        20 |    0.8 |      400 |               2.41 | 16m 6s             |         1750.31 | round 500: 66.9% | ../results_backup/stat/stat_metrics_minibatch_c_20_mb_0.8.csv |
|           65 |        20 |    0.6 |      460 |               1.79 | 13m 43s            |         2361.12 | round 500: 65.5% | ../results_backup/stat/stat_metrics_minibatch_c_20_mb_0.6.csv |
|           65 |        20 |    0.5 |      nan |               1.5  | not reached in 500 |         2817.84 | round 500: 62.3% | ../results_backup/stat/stat_metrics_minibatch_c_20_mb_0.5.csv |
|           65 |        20 |    0.4 |      nan |               1.18 | not reached in 500 |         3571.65 | round 500: 59.4% | ../results_backup/stat/stat_metrics_minibatch_c_20_mb_0.4.csv |
|           65 |        20 |    0.2 |      nan |               0.56 | not reached in 500 |         7556.06 | round 500: 45.2% | ../results_backup/stat/stat_metrics_minibatch_c_20_mb_0.2.csv |

*Computation-only estimates: round duration = expected completion time of the slowest client (Monte Carlo, n=1000000, bimodal capacity profile, Amdahl speed-up with 4 cores, truncation rule: clip); communication delay over the shared link is not included.*

## Table 6 - LSTM (40%)

|   target_pct |   clients |   beta |   rounds |   round_duration_s | total_time   |   avg_load_mbps |
|-------------:|----------:|-------:|---------:|-------------------:|:-------------|----------------:|
|           40 |         5 |    1   |       10 |              25.94 | 4m 19s       |            5.04 |
|           40 |        10 |    1   |       12 |              36.7  | 7m 20s       |            7.13 |
|           40 |        20 |    1   |        8 |              48.79 | 6m 30s       |           10.73 |
|           40 |        10 |    0.2 |       42 |               7.31 | 5m 7s        |           35.8  |
|           40 |        10 |    0.5 |       20 |              18.41 | 6m 8s        |           14.21 |
|           40 |        10 |    0.8 |       12 |              29.48 | 5m 54s       |            8.88 |

*Computation-only estimates: round duration = expected completion time of the slowest client (Monte Carlo, n=1000000, bimodal capacity profile, Amdahl speed-up with 4 cores, truncation rule: clip); communication delay over the shared link is not included.*
