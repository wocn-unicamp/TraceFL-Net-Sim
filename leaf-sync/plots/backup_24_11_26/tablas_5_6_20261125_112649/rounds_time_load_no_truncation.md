## Table 5 - CNN (65%)

|   target_pct |   clients |   beta |   rounds |   round_duration_s | total_time         |   avg_load_mbps | last_eval        | stat_file                                                     |
|-------------:|----------:|-------:|---------:|-------------------:|:-------------------|----------------:|:-----------------|:--------------------------------------------------------------|
|           65 |        20 |    1   |      380 |               3.06 | 19m 22s            |         1382.3  | round 500: 67.2% | ../results_backup/stat/stat_metrics_fedavg_c_20_e_1.csv       |
|           65 |        30 |    1   |      320 |               3.34 | 17m 48s            |         1899.56 | round 500: 69.4% | ../results_backup/stat/stat_metrics_fedavg_c_30_e_1.csv       |
|           65 |        50 |    1   |      280 |               3.69 | 17m 13s            |         2863.32 | round 500: 71.9% | ../results_backup/stat/stat_metrics_fedavg_c_50_e_1.csv       |
|           65 |        20 |    0.9 |      360 |               2.74 | 16m 25s            |         1544.42 | round 500: 67.8% | ../results_backup/stat/stat_metrics_minibatch_c_20_mb_0.9.csv |
|           65 |        20 |    0.8 |      400 |               2.43 | 16m 10s            |         1742.32 | round 500: 66.9% | ../results_backup/stat/stat_metrics_minibatch_c_20_mb_0.8.csv |
|           65 |        20 |    0.6 |      460 |               1.81 | 13m 51s            |         2338.33 | round 500: 65.5% | ../results_backup/stat/stat_metrics_minibatch_c_20_mb_0.6.csv |
|           65 |        20 |    0.5 |      nan |               1.51 | not reached in 500 |         2795.55 | round 500: 62.3% | ../results_backup/stat/stat_metrics_minibatch_c_20_mb_0.5.csv |
|           65 |        20 |    0.4 |      nan |               1.19 | not reached in 500 |         3560.59 | round 500: 59.4% | ../results_backup/stat/stat_metrics_minibatch_c_20_mb_0.4.csv |
|           65 |        20 |    0.2 |      nan |               0.57 | not reached in 500 |         7435.95 | round 500: 45.2% | ../results_backup/stat/stat_metrics_minibatch_c_20_mb_0.2.csv |

*Computation-only estimates: round duration = expected completion time of the slowest client (Monte Carlo, n=1000000, bimodal capacity profile, Amdahl speed-up with 4 cores, truncation rule: none); communication delay over the shared link is not included.*

## Table 6 - LSTM (40%)

|   target_pct |   clients |   beta |   rounds |   round_duration_s | total_time   |   avg_load_mbps |
|-------------:|----------:|-------:|---------:|-------------------:|:-------------|----------------:|
|           40 |         5 |    1   |       10 |              39.07 | 6m 31s       |            3.35 |
|           40 |        10 |    1   |       12 |              60.91 | 12m 11s      |            4.3  |
|           40 |        20 |    1   |        8 |              92.07 | 12m 17s      |            5.69 |
|           40 |        10 |    0.2 |       42 |              11.75 | 8m 13s       |           22.28 |
|           40 |        10 |    0.5 |       20 |              30.62 | 10m 12s      |            8.55 |
|           40 |        10 |    0.8 |       12 |              49.03 | 9m 48s       |            5.34 |

*Computation-only estimates: round duration = expected completion time of the slowest client (Monte Carlo, n=1000000, bimodal capacity profile, Amdahl speed-up with 4 cores, truncation rule: none); communication delay over the shared link is not included.*
