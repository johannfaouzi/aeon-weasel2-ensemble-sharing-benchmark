# WEASEL 2.0 ensemble-sharing: speed and memory report

Correctness (bit-identical output) is checked separately via `make test`, not here -- this report is about speed and memory only.

## Real datasets (`make speed`)

| dataset          |   n_cases_train |   n_timepoints |   fit_time_grouped |   fit_time_original |   transform_time_grouped |   transform_time_original |   fit_speedup |   transform_speedup |
|:-----------------|----------------:|---------------:|-------------------:|--------------------:|-------------------------:|--------------------------:|--------------:|--------------------:|
| ArrowHead        |              36 |            251 |              0.323 |               0.423 |                    0.298 |                     0.38  |         1.308 |               1.273 |
| GunPoint         |              50 |            150 |              0.338 |               0.434 |                    0.162 |                     0.213 |         1.286 |               1.309 |
| ItalyPowerDemand |              67 |             24 |              0.175 |               0.34  |                    0.157 |                     0.319 |         1.945 |               2.027 |

![fit_transform speedup, real datasets](speed_fit_speedup.png)

## Synthetic data, growing size (`make scaling`)

| config   |   n_cases |   n_timepoints |   n_classes |   fit_time_grouped |   fit_time_original |   transform_time_grouped |   transform_time_original |   fit_speedup |   transform_speedup |
|:---------|----------:|---------------:|------------:|-------------------:|--------------------:|-------------------------:|--------------------------:|--------------:|--------------------:|
| large-a  |       280 |            120 |           3 |              3.038 |               4.286 |                    0.189 |                     0.317 |         1.411 |               1.682 |
| large-b  |       500 |            200 |           5 |              7.659 |               9.342 |                    0.618 |                     0.846 |         1.22  |               1.368 |
| medium-a |       280 |             50 |           2 |              1.245 |               2.236 |                    0.057 |                     0.127 |         1.797 |               2.232 |
| medium-b |       300 |             60 |           3 |              1.466 |               2.508 |                    0.069 |                     0.144 |         1.71  |               2.083 |
| small-a  |        80 |             60 |           2 |              0.285 |               0.445 |                    0.022 |                     0.042 |         1.562 |               1.896 |
| small-b  |       200 |             40 |           4 |              0.479 |               0.778 |                    0.021 |                     0.051 |         1.624 |               2.455 |

![fit_transform speedup, synthetic data](scaling_fit_speedup.png)

## Peak memory (`make memory`)

| config   |   n_cases |   n_timepoints |   n_classes |   original_mib |   grouped_mib |   peak_rss_ratio |
|:---------|----------:|---------------:|------------:|---------------:|--------------:|-----------------:|
| large-a  |       280 |            120 |           3 |        445.219 |       444.91  |            0.999 |
| large-b  |       500 |            200 |           5 |        626.785 |       628.031 |            1.002 |
| medium-a |       280 |             50 |           2 |        393.703 |       384.977 |            0.978 |
| medium-b |       300 |             60 |           3 |        402.008 |       390.914 |            0.972 |
| small-a  |        80 |             60 |           2 |        259.859 |       267.582 |            1.03  |
| small-b  |       200 |             40 |           4 |        289.5   |       293.332 |            1.013 |

![peak RSS ratio](memory_ratio.png)

## Parallelism (`make parallel`)

| config   |   n_jobs | implementation   |   fit_time |   transform_time |   fit_speedup_vs_original_n_jobs_1 |   peak_rss_mib |
|:---------|---------:|:-----------------|-----------:|-----------------:|-----------------------------------:|---------------:|
| large-a  |        1 | grouped          |      3.053 |            0.189 |                              1.5   |        445.984 |
| large-a  |        1 | original         |      4.58  |            0.344 |                              1     |        444.945 |
| large-a  |        2 | grouped          |      3.424 |            0.242 |                              1.338 |        460.129 |
| large-a  |        2 | original         |      4.842 |            0.39  |                              0.946 |        462.613 |
| large-a  |        4 | grouped          |      3.6   |            0.227 |                              1.272 |        489.602 |
| large-a  |        4 | original         |      5.175 |            0.413 |                              0.885 |        493.914 |
| large-b  |        1 | grouped          |      8.908 |            0.686 |                              1.221 |        625.836 |
| large-b  |        1 | original         |     10.875 |            0.935 |                              1     |        621.035 |
| large-b  |        2 | grouped          |      8.548 |            0.681 |                              1.272 |        661.477 |
| large-b  |        2 | original         |     10.247 |            0.908 |                              1.061 |        682.777 |
| large-b  |        4 | grouped          |      8.459 |            0.657 |                              1.286 |        737.152 |
| large-b  |        4 | original         |     10.355 |            0.916 |                              1.05  |        725.996 |
| medium-a |        1 | grouped          |      1.276 |            0.057 |                              1.783 |        384.188 |
| medium-a |        1 | original         |      2.274 |            0.127 |                              1     |        393.676 |
| medium-a |        2 | grouped          |      1.443 |            0.084 |                              1.576 |        385.16  |
| medium-a |        2 | original         |      2.621 |            0.178 |                              0.867 |        398.445 |
| medium-a |        4 | grouped          |      1.547 |            0.077 |                              1.47  |        396.762 |
| medium-a |        4 | original         |      2.808 |            0.181 |                              0.81  |        411.332 |

![fit_transform time against n_jobs](parallel_fit_time.png)
