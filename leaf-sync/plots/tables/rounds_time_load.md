## Table 5 - CNN (65%)

|   target_pct |   clients |   beta |   rounds |   round_duration_s | total_time         |   avg_load_mbps | last_eval        | stat_file                                                     |
|-------------:|----------:|-------:|---------:|-------------------:|:-------------------|----------------:|:-----------------|:--------------------------------------------------------------|
|           65 |         3 |    1   |      nan |               1.64 | not reached in 500 |          387.01 | round 500: 47.4% | ../results_backup/stat/stat_metrics_fedavg_c_3_e_1.csv        |
|           65 |         5 |    1   |      nan |               1.98 | not reached in 500 |          534.2  | round 500: 53.0% | ../results_backup/stat/stat_metrics_fedavg_c_5_e_1.csv        |
|           65 |        10 |    1   |      nan |               2.45 | not reached in 500 |          861.97 | round 500: 59.0% | ../results_backup/stat/stat_metrics_fedavg_c_10_e_1.csv       |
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

## Table 6 - LSTM (45%)

|   target_pct |   clients |   beta |   rounds |   round_duration_s | total_time        |   avg_load_mbps | last_eval       | stat_file                                                                 |
|-------------:|----------:|-------:|---------:|-------------------:|:------------------|----------------:|:----------------|:--------------------------------------------------------------------------|
|           45 |         3 |    1   |      nan |              14.91 | not reached in 50 |            5.26 | round 50: 33.5% | ../results_backup/stat/stat_metrics_shakespeare_fedavg_c_3_e_1.csv        |
|           45 |         4 |    1   |      nan |              17.53 | not reached in 50 |            5.97 | round 50: 38.5% | ../results_backup/stat/stat_metrics_shakespeare_fedavg_c_4_e_1.csv        |
|           45 |         5 |    1   |      nan |              19.75 | not reached in 50 |            6.63 | round 50: 42.6% | ../results_backup/stat/stat_metrics_shakespeare_fedavg_c_5_e_1.csv        |
|           45 |         8 |    1   |       16 |              24.9  | 6m 38s            |            8.41 | round 50: 44.5% | ../results_backup/stat/stat_metrics_shakespeare_fedavg_c_8_e_1.csv        |
|           45 |        10 |    1   |       18 |              27.55 | 8m 16s            |            9.5  | round 50: 45.1% | ../results_backup/stat/stat_metrics_shakespeare_fedavg_c_10_e_1.csv       |
|           45 |        20 |    1   |       12 |              36.36 | 7m 16s            |           14.39 | round 50: 51.7% | ../results_backup/stat/stat_metrics_shakespeare_fedavg_c_20_e_1.csv       |
|           45 |        10 |    0.9 |       16 |              24.9  | 6m 38s            |           10.51 | round 50: 44.0% | ../results_backup/stat/stat_metrics_shakespeare_minibatch_c_10_mb_0.9.csv |
|           45 |        10 |    0.8 |       16 |              22.12 | 5m 54s            |           11.83 | round 50: 44.4% | ../results_backup/stat/stat_metrics_shakespeare_minibatch_c_10_mb_0.8.csv |
|           45 |        10 |    0.6 |       36 |              16.59 | 9m 57s            |           15.77 | round 50: 46.0% | ../results_backup/stat/stat_metrics_shakespeare_minibatch_c_10_mb_0.6.csv |
|           45 |        10 |    0.5 |       32 |              13.81 | 7m 22s            |           18.96 | round 50: 44.9% | ../results_backup/stat/stat_metrics_shakespeare_minibatch_c_10_mb_0.5.csv |
|           45 |        10 |    0.4 |      nan |              11.07 | not reached in 50 |           23.65 | round 50: 42.8% | ../results_backup/stat/stat_metrics_shakespeare_minibatch_c_10_mb_0.4.csv |
|           45 |        10 |    0.2 |      nan |               5.54 | not reached in 50 |           47.26 | round 50: 40.7% | ../results_backup/stat/stat_metrics_shakespeare_minibatch_c_10_mb_0.2.csv |

*Computation-only estimates: round duration = expected completion time of the slowest client (Monte Carlo, n=1000000, bimodal capacity profile, Amdahl speed-up with 4 cores, truncation rule: reject); communication delay over the shared link is not included.*
