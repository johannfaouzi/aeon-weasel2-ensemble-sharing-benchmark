# Benchmark: WEASEL 2.0 ensemble-sharing in aeon

This repository checks the change to aeon's `WEASELTransformerV2` proposed in [aeon#4192](https://github.com/aeon-toolkit/aeon/pull/4192) against the original implementation, and measures the speed and memory effect of the change.

[WEASEL 2.0](https://github.com/aeon-toolkit/aeon/blob/main/aeon/classification/dictionary_based/_weasel_v2.py) builds an ensemble of SFA-based dictionary transforms. Each ensemble member draws its own `(window_size, dilation, word_length, norm, binning_strategy)` at random, and for every drawn config both `first_difference` settings are run, so a typical ensemble has 100 to 300 members. For `feature_selection="chi2_top_k"` (the default), many of these members end up sharing part of their configuration by chance: the proposed change groups members by the parts of the config they have in common and reuses the shared intermediate results (the variance pass used to pick `support`, the Fourier transform, and the breakpoints/words/feature-selected bag-of-words block itself) across the group, instead of recomputing them independently per member. Members are still combined exactly as before; only the redundant internal computation is removed. Within each member, the change also replaces a few slow steps with faster equivalents that give the same values: the chi2 p-values used for feature selection, the word counting, the list of distinct words and the sort behind the breakpoints. Other `feature_selection` settings are unaffected and keep using the original per-member path.

The questions this repository answers: does the change produce the exact same output as the original (`make test`), how much faster is it in practice (`make speed`, `make scaling`), and does it use more memory to do the sharing (`make memory`)?

## Reproducing the results

The benchmark tests the exact code of the pull request: `requirements.txt` installs aeon from the pull request branch, pinned to the commit the results below were obtained at. The other dependencies are pinned to the versions used for the results below.

```bash
python -m venv .venv && source .venv/bin/activate
make install    # pip install -r requirements.txt
make original   # clone aeon-toolkit/aeon at the PR's base commit into external/aeon-original
make test       # the grouped path is bit-identical to the original
make quick      # a couple of minutes, to check that everything runs
```

Then, depending on the time available:

```bash
make speed      # minutes: fit_transform/transform timing on real UCR/UEA datasets
make scaling    # minutes: fit_transform/transform timing on synthetic data of growing size
make memory     # minutes: peak RSS of fit_transform+transform, original vs grouped
make parallel   # ~10 minutes: time and peak RSS with n_jobs = 1, 2, 4
make analyze    # seconds: rebuild analysis/REPORT.md and its figures from results/
```

`results/` contains the raw results of the reported run (`speed.csv`, `scaling.csv`, `memory.csv`, `parallel.csv`), one row per (dataset or config) x (implementation), and per `n_jobs` in `parallel.csv`. `analysis/` contains the report summarised under Results below, with its figures.

Notes on reproducing in a different environment:

- `make speed` downloads its real datasets through aeon on first use. Datasets that are not already cached locally and that need a network download (in our run: Chinatown, Coffee, BME, which aeon fetches from Zenodo) are skipped with a warning rather than failing the whole command, so a sandboxed or offline environment still produces partial results for whichever datasets are available.
- `make memory` measures peak RSS with GNU `time -v`. On Linux `/usr/bin/time` is usually GNU time already. On macOS, `/usr/bin/time` is the BSD variant, which has no `-v`: run `brew install gnu-time` first. `benchmark.py` uses `gtime` automatically when it is on the PATH.

## Design

- **Variants:**
  - `original`: `WEASELTransformerV2` from aeon at the PR's base commit (`external/aeon-original`, fetched by `make original`), unmodified;
  - `grouped`: the same class with the ensemble-sharing change applied, `feature_selection="chi2_top_k"` (its default), same `random_state`.
- **Speed, real datasets (`make speed`):** a handful of small-to-medium UCR datasets (`ArrowHead`, `GunPoint`, `ItalyPowerDemand`, `Chinatown`, `Coffee`, `BME`), not the full archive — chosen to span series length and training-set size rather than for exhaustive coverage. Each dataset is timed after a warm-up run, and the reported time is the minimum of 3 runs, alternating between the two implementations (see below).
- **Speed, synthetic data of growing size (`make scaling`):** random series at six `(n_cases, n_timepoints, n_classes)` configurations spanning aeon's own small/medium/large ensemble-size regimes (`ENSEMBLE_SIZE_SMALL/MEDIUM/LARGE`, selected internally by aeon from `n_cases` and `n_timepoints`), so the comparison covers ensembles of about 100, 200 and 300 members rather than just one size.
- **Memory (`make memory`):** each `(implementation, config)` pair runs in its own fresh `python3` subprocess (so the two implementations' allocator state can't contaminate each other), wrapped in `/usr/bin/time -v`, and peak RSS is read from its "Maximum resident set size" line.
- **Parallelism (`make parallel`):** three synthetic configs (`medium-a`, `large-a`, `large-b`) with `n_jobs` = 1, 2 and 4 for both implementations, recording fit and transform times and peak RSS. The original runs ensemble members in joblib threads; the grouped path runs its L1 groups in joblib threads, largest groups first.
- **Warm-up:** aeon's SFA kernels are `@njit(cache=True)`-compiled per (function, type signature), and the on-disk numba cache persists across processes but not across the first use of a given signature in a fresh environment. The first call to a given function in a fresh process pays a real, sometimes large, one-off compilation cost, which can make whichever implementation happens to run first in a timed comparison look misleadingly slower (we saw this directly: an early, unguarded comparison showed the grouped implementation 2.5x slower and using 22% more memory than the original on a large config; with a warm-up call added before timing, both numbers moved to the grouped implementation being faster and memory being within 2%). To avoid this, `benchmark.py` runs both implementations once on a small array before any timed run, and each reported time is the minimum of 3 repeated runs (2 for `large-b`). The runs alternate between the two implementations, so that a slowdown of the machine affects both rather than whichever happens to run during it.
- **Test:** `tests/test_matches_original.py` checks that `fit_transform` and `transform` are bit-identical (`np.array_equal`, same dtype) between `original` and `grouped`, for the same `random_state`, on several synthetic configurations spanning the small/medium/large ensemble-size regimes, on three real datasets (skipped if they can't be downloaded), with non-default parameters (`norm_options`, `word_lengths`, `use_first_differences`, `min_window`, `max_feature_count`), and with `n_jobs` = 2, 4 and -1 for the grouped path against `n_jobs=1` for the original.

## Results

The reported run used Python 3.10 on a single Linux x86_64 machine (a sandboxed VM), with aeon at commit `6c9cc0744` for `original` and the same commit with the PR's change applied for `grouped`. The full tables are in [`analysis/REPORT.md`](analysis/REPORT.md).

**In short:** the two implementations produce bit-identical output on every dataset, configuration, parameter setting and `n_jobs` value tested (`make test`, 19/19 passing). The grouped implementation is faster everywhere: 1.6x to 2.5x for `fit_transform` on the real datasets and 1.3x to 2.0x on the synthetic configs, with larger gains on `transform` (1.4x to 2.5x). The gain tracks how many ensemble members happen to share a configuration (see the table below). Peak memory is unchanged: the grouped/original ratio is between 0.96 and 1.02 on every config, with no consistent direction. `n_jobs` > 1 does not speed up either implementation on this machine, for a reason that lies in the shared SFA kernels rather than in this change (see Parallelism).

### Speed, real datasets

| dataset          | n_cases_train | n_timepoints | fit_speedup | transform_speedup |
|:-----------------|--------------:|-------------:|------------:|------------------:|
| ArrowHead        | 36 | 251 | 1.78x | 1.49x |
| GunPoint         | 50 | 150 | 1.65x | 1.52x |
| ItalyPowerDemand | 67 | 24  | 2.49x | 2.36x |

Chinatown, Coffee and BME were skipped in this run because the sandbox could not download them from Zenodo; `make speed` includes them wherever aeon can download them.

![fit_transform speedup, real datasets](analysis/speed_fit_speedup.png)

### Speed, synthetic data of growing size

| config   | n_cases | n_timepoints | n_classes | ensemble slots | L1 reuse | L2 reuse | L3 reuse | fit_speedup | transform_speedup |
|:---------|--------:|-------------:|----------:|---------------:|---------:|---------:|---------:|------------:|------------------:|
| small-a  | 80  | 60  | 2 | 100 | 34% | 24% | 16% | 1.83x | 2.09x |
| small-b  | 200 | 40  | 4 | 100 | 40% | 30% | 20% | 1.84x | 2.54x |
| medium-a | 280 | 50  | 2 | 200 | 48% | 32% | 17% | 2.01x | 2.42x |
| medium-b | 300 | 60  | 3 | 200 | 45% | 31% | 18% | 1.90x | 2.22x |
| large-a  | 280 | 120 | 3 | 300 | 33% | 18% | 11% | 1.57x | 1.73x |
| large-b  | 500 | 200 | 5 | 300 | 20% | 12% | 6%  | 1.33x | 1.43x |

"Ensemble slots" is `ensemble_size` x 2 (both `first_difference` settings), and "L1/L2/L3 reuse" is the share of slots whose cache key was already computed by another slot, i.e. 1 - (distinct keys / slots), for `random_state=7`. The speedup follows the L1 reuse: the per-group variance pass (`_binning_dft`) is the largest single cost of the grouped path (about 60% of its fit time on `medium-a` and `large-a`, by `cProfile`), and L1 sharing is what removes repeats of it. Longer series allow more window sizes and dilations, so on `large-b` fewer slots collide.

The faster per-member steps add about 1.1x to 1.25x to the sharing alone (measured against the first version of the change, both alternating in one process). They matter more once the separate SFA kernel PR removes the cost of `_binning_dft`: on top of it, they make `fit_transform` 1.7x to 2.2x faster.

![fit_transform speedup, synthetic data](analysis/scaling_fit_speedup.png)

### Memory

| config   | n_cases | n_timepoints | n_classes | original (MiB) | grouped (MiB) | ratio |
|:---------|--------:|-------------:|----------:|---------------:|--------------:|------:|
| small-a  | 80  | 60  | 2 | 260 | 264 | 1.02 |
| small-b  | 200 | 40  | 4 | 289 | 291 | 1.00 |
| medium-a | 280 | 50  | 2 | 392 | 378 | 0.96 |
| medium-b | 300 | 60  | 3 | 402 | 389 | 0.97 |
| large-a  | 280 | 120 | 3 | 446 | 447 | 1.00 |
| large-b  | 500 | 200 | 5 | 626 | 625 | 1.00 |

The grouped path processes one L1 group at a time with `n_jobs=1` and frees that group's dilated series and Fourier arrays before starting the next, so its intermediate memory does not accumulate across the ensemble. What it keeps for `transform` (breakpoints, support and selected words per distinct L3 key) is what the original keeps in its `SFA_transformers`. An earlier, unguarded comparison had shown 22% more peak RSS for the grouped path; the gap disappeared once the numba warm-up was added (see Design), so it was a measurement artifact.

![peak RSS ratio](analysis/memory_ratio.png)

### Parallelism

| config   | n_jobs | original fit (s) | grouped fit (s) | original peak RSS (MiB) | grouped peak RSS (MiB) |
|:---------|-------:|-----------------:|----------------:|------------------------:|-----------------------:|
| medium-a | 1 | 4.48  | 2.21  | 394 | 380 |
| medium-a | 2 | 5.05  | 2.50  | 400 | 378 |
| medium-a | 4 | 4.70  | 2.32  | 409 | 381 |
| large-a  | 1 | 7.60  | 4.82  | 444 | 447 |
| large-a  | 2 | 8.66  | 5.56  | 470 | 411 |
| large-a  | 4 | 8.14  | 5.11  | 491 | 488 |
| large-b  | 1 | 15.46 | 11.61 | 626 | 626 |
| large-b  | 2 | 17.28 | 13.12 | 662 | 632 |
| large-b  | 4 | 16.51 | 12.25 | 729 | 740 |

(`large-a` and `large-b` use the minimum of 2 runs instead of 3 to keep each invocation short.)

![fit_transform time against n_jobs](analysis/parallel_fit_time.png)

More threads do not help either implementation: both are 5% to 15% slower with 2 or 4 threads than with one. The grouped path stays 1.3x to 2.0x ahead of the original at every `n_jobs`, and peak memory grows with `n_jobs` at about the same rate for both, since each thread holds its own group's (or member's) arrays.

The cause is in the shared SFA kernels in `_sfa_fast.py`, not in the threading of either implementation. `_binning_dft` and `_mft` call `scipy.fft.rfft` inside numba `objmode` blocks, which must hold the GIL; `_binning_dft` does so once per case inside a `prange` loop (104 groups x 280 cases, so about 29,000 separate FFT calls for one `medium-a` fit), so numba's worker threads and joblib's threads all queue on the GIL. A separate pull request batches these FFT calls and makes the other kernels release the GIL; with it, `n_jobs` > 1 speeds up both implementations.

### Limitations

- One machine: absolute times will differ elsewhere, the ratios less so. Even on this machine, a shared VM, times varied by up to 1.7x between sessions, and the original varied more than the grouped path because its many small FFT calls compete for the GIL. An earlier run of the first version of this change, on a less busy machine, measured 1.2x to 1.8x on the synthetic configs.
- A handful of real datasets, not the full UCR/UEA archive, and three of the originally intended six could not be downloaded in this sandboxed run (see above) — the speedup range above should be read as indicative of the regimes tested, not as a claim about the archive as a whole.
- One 4-core machine for the parallelism experiment. With more cores, or once the FFT calls in `_binning_dft` stop holding the GIL, `n_jobs` > 1 may pay off for both implementations.
- Peak RSS is measured for a single `fit_transform` + `transform` call per subprocess.
