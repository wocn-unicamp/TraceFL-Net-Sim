## Table 5 - CNN (65%)

|   target_pct |   clients |   beta |   rounds |   round_duration_s | total_time         |   avg_load_mbps | last_eval        | stat_file                                                     |
|-------------:|----------:|-------:|---------:|-------------------:|:-------------------|----------------:|:-----------------|:--------------------------------------------------------------|
|           65 |        20 |    1   |      380 |               2.92 | 18m 28s            |         1449.65 | round 500: 67.2% | ../results_backup/stat/stat_metrics_fedavg_c_20_e_1.csv       |
|           65 |        30 |    1   |      320 |               3.18 | 16m 56s            |         1995.99 | round 500: 69.4% | ../results_backup/stat/stat_metrics_fedavg_c_30_e_1.csv       |
|           65 |        50 |    1   |      280 |               3.5  | 16m 20s            |         3019.02 | round 500: 71.9% | ../results_backup/stat/stat_metrics_fedavg_c_50_e_1.csv       |
|           65 |        20 |    0.9 |      360 |               2.6  | 15m 37s            |         1623.81 | round 500: 67.8% | ../results_backup/stat/stat_metrics_minibatch_c_20_mb_0.9.csv |
|           65 |        20 |    0.8 |      400 |               2.36 | 15m 44s            |         1790.86 | round 500: 66.9% | ../results_backup/stat/stat_metrics_minibatch_c_20_mb_0.8.csv |
|           65 |        20 |    0.6 |      460 |               1.74 | 13m 19s            |         2433.5  | round 500: 65.5% | ../results_backup/stat/stat_metrics_minibatch_c_20_mb_0.6.csv |
|           65 |        20 |    0.5 |      nan |               1.46 | not reached in 500 |         2902.51 | round 500: 62.3% | ../results_backup/stat/stat_metrics_minibatch_c_20_mb_0.5.csv |
|           65 |        20 |    0.4 |      nan |               1.16 | not reached in 500 |         3633.36 | round 500: 59.4% | ../results_backup/stat/stat_metrics_minibatch_c_20_mb_0.4.csv |
|           65 |        20 |    0.2 |      nan |               0.54 | not reached in 500 |         7869.2  | round 500: 45.2% | ../results_backup/stat/stat_metrics_minibatch_c_20_mb_0.2.csv |

*Computation-only estimates: round duration = expected completion time of the slowest client (Monte Carlo, n=1000000, bimodal capacity profile, Amdahl speed-up with 4 cores, truncation rule: reject); communication delay over the shared link is not included.*

## Table 6 - LSTM (40%)

|   target_pct |   clients |   beta |   rounds |   round_duration_s | total_time   |   avg_load_mbps |
|-------------:|----------:|-------:|---------:|-------------------:|:-------------|----------------:|
|           40 |         5 |    1   |       10 |              19.75 | 3m 17s       |            6.63 |
|           40 |        10 |    1   |       12 |              27.55 | 5m 31s       |            9.5  |
|           40 |        20 |    1   |        8 |              36.36 | 4m 51s       |           14.39 |
|           40 |        10 |    0.2 |       42 |               5.54 | 3m 53s       |           47.26 |
|           40 |        10 |    0.5 |       20 |              13.81 | 4m 36s       |           18.96 |
|           40 |        10 |    0.8 |       12 |              22.12 | 4m 25s       |           11.83 |

*Computation-only estimates: round duration = expected completion time of the slowest client (Monte Carlo, n=1000000, bimodal capacity profile, Amdahl speed-up with 4 cores, truncation rule: reject); communication delay over the shared link is not included.*
