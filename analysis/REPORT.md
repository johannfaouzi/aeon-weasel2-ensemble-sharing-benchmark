# WEASEL 2.0 ensemble-sharing: speed and memory report

Correctness (bit-identical output) is checked separately via `make test`, not here -- this report is about speed and memory only.

## Real datasets (`make speed`)

| dataset          |   n_cases_train |   n_timepoints |   fit_time_grouped |   fit_time_original |   transform_time_grouped |   transform_time_original |   fit_speedup |   transform_speedup |
|:-----------------|----------------:|---------------:|-------------------:|--------------------:|-------------------------:|--------------------------:|--------------:|--------------------:|
| ArrowHead        |              36 |            251 |              0.403 |               0.719 |                    0.454 |                     0.676 |         1.782 |               1.489 |
| GunPoint         |              50 |            150 |              0.454 |               0.748 |                    0.245 |                     0.373 |         1.647 |               1.522 |
| ItalyPowerDemand |              67 |             24 |              0.266 |               0.662 |                    0.236 |                     0.557 |         2.488 |               2.357 |

![fit_transform speedup, real datasets](speed_fit_speedup.png)

## Synthetic data, growing size (`make scaling`)

| config   |   n_cases |   n_timepoints |   n_classes |   fit_time_grouped |   fit_time_original |   transform_time_grouped |   transform_time_original |   fit_speedup |   transform_speedup |
|:---------|----------:|---------------:|------------:|-------------------:|--------------------:|-------------------------:|--------------------------:|--------------:|--------------------:|
| large-a  |       280 |            120 |           3 |              4.874 |               7.652 |                    0.279 |                     0.484 |         1.57  |               1.732 |
| large-b  |       500 |            200 |           5 |             11.899 |              15.798 |                    0.897 |                     1.286 |         1.328 |               1.434 |
| medium-a |       280 |             50 |           2 |              2.243 |               4.502 |                    0.077 |                     0.186 |         2.007 |               2.42  |
| medium-b |       300 |             60 |           3 |              2.566 |               4.88  |                    0.097 |                     0.215 |         1.902 |               2.219 |
| small-a  |        80 |             60 |           2 |              0.44  |               0.804 |                    0.028 |                     0.06  |         1.828 |               2.094 |
| small-b  |       200 |             40 |           4 |              0.887 |               1.632 |                    0.029 |                     0.074 |         1.839 |               2.536 |

![fit_transform speedup, synthetic data](scaling_fit_speedup.png)

## Peak memory (`make memory`)

| config   |   n_cases |   n_timepoints |   n_classes |   original_mib |   grouped_mib |   peak_rss_ratio |
|:---------|----------:|---------------:|------------:|---------------:|--------------:|-----------------:|
| large-a  |       280 |            120 |           3 |        445.586 |       446.988 |            1.003 |
| large-b  |       500 |            200 |           5 |        625.707 |       625.23  |            0.999 |
| medium-a |       280 |             50 |           2 |        391.926 |       377.68  |            0.964 |
| medium-b |       300 |             60 |           3 |        402.312 |       388.898 |            0.967 |
| small-a  |        80 |             60 |           2 |        260.02  |       263.918 |            1.015 |
| small-b  |       200 |             40 |           4 |        289.344 |       290.637 |            1.004 |

![peak RSS ratio](memory_ratio.png)

## Parallelism (`make parallel`)

| config   |   n_jobs | implementation   |   fit_time |   transform_time |   fit_speedup_vs_original_n_jobs_1 |   peak_rss_mib |
|:---------|---------:|:-----------------|-----------:|-----------------:|-----------------------------------:|---------------:|
| large-a  |        1 | grouped          |      4.817 |            0.275 |                              1.577 |        446.98  |
| large-a  |        1 | original         |      7.597 |            0.485 |                              1     |        444.184 |
| large-a  |        2 | grouped          |      5.56  |            0.353 |                              1.366 |        410.852 |
| large-a  |        2 | original         |      8.661 |            0.592 |                              0.877 |        469.547 |
| large-a  |        4 | grouped          |      5.106 |            0.342 |                              1.488 |        488.172 |
| large-a  |        4 | original         |      8.142 |            0.618 |                              0.933 |        490.852 |
| large-b  |        1 | grouped          |     11.608 |            0.893 |                              1.332 |        625.57  |
| large-b  |        1 | original         |     15.457 |            1.257 |                              1     |        625.664 |
| large-b  |        2 | grouped          |     13.117 |            0.985 |                              1.178 |        632.402 |
| large-b  |        2 | original         |     17.282 |            1.369 |                              0.894 |        661.727 |
| large-b  |        4 | grouped          |     12.251 |            0.97  |                              1.262 |        739.691 |
| large-b  |        4 | original         |     16.513 |            1.36  |                              0.936 |        729.242 |
| medium-a |        1 | grouped          |      2.214 |            0.077 |                              2.023 |        380.414 |
| medium-a |        1 | original         |      4.479 |            0.188 |                              1     |        393.824 |
| medium-a |        2 | grouped          |      2.499 |            0.13  |                              1.793 |        377.508 |
| medium-a |        2 | original         |      5.047 |            0.289 |                              0.887 |        399.797 |
| medium-a |        4 | grouped          |      2.316 |            0.122 |                              1.934 |        381.445 |
| medium-a |        4 | original         |      4.697 |            0.292 |                              0.954 |        408.879 |

![fit_transform time against n_jobs](parallel_fit_time.png)
