"""Benchmark: WEASEL 2.0 ensemble-sharing vs the original implementation.

Compares aeon's WEASELTransformerV2 (feature_selection="chi2_top_k") against
the grouped/cached implementation added on the weasel2-ensemble-sharing
branch: fit_transform/transform time, and peak memory. Correctness
(bit-identical output) is checked separately in tests/, not here -- this
benchmark is about speed and memory only.
"""

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ORIGINAL_PATH = (
    HERE
    / "external"
    / "aeon-original"
    / "aeon"
    / "classification"
    / "dictionary_based"
    / "_weasel_v2.py"
)

# A handful of real, equal-length, univariate UCR/UEA datasets spanning
# different series lengths and training-set sizes -- not the full archive.
# aeon downloads these on first use, so this needs network access; any
# dataset that can't be downloaded (e.g. no network) is skipped with a
# warning rather than failing the whole run.
REAL_DATASETS = [
    "ArrowHead",  # 36 train / 175 test, length 251, 3 classes
    "GunPoint",  # 50 / 150, length 150, 2 classes
    "ItalyPowerDemand",  # 67 / 1029, length 24, 2 classes
    "Chinatown",  # 20 / 343, length 24, 2 classes
    "Coffee",  # 28 / 28, length 286, 2 classes
    "BME",  # 30 / 150, length 128, 3 classes
]

# name -> (n_cases, n_timepoints, n_classes). Spans the small/medium/large
# ensemble-size regimes WEASELTransformerV2 switches between
# (SWITCH_SMALL_INSTANCES=250, SWITCH_MEDIUM_LENGTH=100), which the real
# datasets above don't reach (all have fewer than 250 training cases).
SYNTHETIC_CONFIGS = {
    "small-a": (80, 60, 2),
    "small-b": (200, 40, 4),
    "medium-a": (280, 50, 2),
    "medium-b": (300, 60, 3),
    "large-a": (280, 120, 3),
    "large-b": (500, 200, 5),
}


def _load_original_cls():
    if not ORIGINAL_PATH.exists():
        raise SystemExit(f"{ORIGINAL_PATH} not found -- run `make original` first.")
    spec = importlib.util.spec_from_file_location("_orig_weasel_v2", ORIGINAL_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_orig_weasel_v2"] = mod
    spec.loader.exec_module(mod)
    return mod.WEASELTransformerV2


def _load_new_cls():
    from aeon.classification.dictionary_based._weasel_v2 import WEASELTransformerV2

    return WEASELTransformerV2


def make_synthetic(n_cases, n_timepoints, n_classes, random_state=123):
    rng = np.random.RandomState(random_state)
    y = rng.randint(0, n_classes, size=n_cases)
    X = rng.randn(n_cases, 1, n_timepoints).astype(np.float64)
    for c in range(n_classes):
        X[y == c] += c * 0.5
    Xte = rng.randn(max(20, n_cases // 4), 1, n_timepoints).astype(np.float64)
    yte = rng.randint(0, n_classes, size=Xte.shape[0])
    return X, y, Xte, yte


def load_real(name):
    from aeon.datasets import load_classification

    X, y = load_classification(name, split="train")
    Xte, yte = load_classification(name, split="test")
    return X, y, Xte, yte


def warmup():
    """Run both implementations once so every numba kernel they share is
    JIT-compiled (and its on-disk cache populated) before any timed
    measurement.

    Without this, whichever implementation happens to run first on a given
    array dtype/ndim pays a one-off compilation cost that has nothing to do
    with the algorithm -- in early exploration this made a fit_transform
    look several times slower than it really was.
    """
    X, y, Xte, _ = make_synthetic(40, 30, 2, random_state=0)
    for cls in (_load_original_cls(), _load_new_cls()):
        clf = cls(random_state=0, n_jobs=1)
        clf.fit_transform(X, y)
        clf.transform(Xte)


def time_one(cls, X, y, Xte, random_state, repeats, n_jobs=1):
    """Minimum fit/transform time over `repeats` runs (after warmup) -- the
    minimum, rather than the mean, is the standard way to get a measurement
    that isn't inflated by scheduling jitter or a stray GC pause.
    """
    fit_times, transform_times = [], []
    out_shapes = None
    for _ in range(repeats):
        clf = cls(random_state=random_state, n_jobs=n_jobs)
        t0 = time.perf_counter()
        w_tr = clf.fit_transform(X, y)
        fit_times.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        w_te = clf.transform(Xte)
        transform_times.append(time.perf_counter() - t0)
        out_shapes = (w_tr.shape, w_te.shape)
    return min(fit_times), min(transform_times), out_shapes


def time_both(orig_cls, new_cls, X, y, Xte, random_state, repeats, n_jobs=1):
    """Run time_one for both implementations, alternating between them.

    Alternating spreads any slowdown of the machine over both implementations
    instead of biasing whichever runs during it.
    """
    runs = {"original": [], "grouped": []}
    for _ in range(repeats):
        for label, cls in [("original", orig_cls), ("grouped", new_cls)]:
            runs[label].append(time_one(cls, X, y, Xte, random_state, 1, n_jobs))
    return {
        label: (min(r[0] for r in rs), min(r[1] for r in rs), rs[0][2])
        for label, rs in runs.items()
    }


def cmd_speed(args):
    warmup()
    orig_cls, new_cls = _load_original_cls(), _load_new_cls()
    rows = []
    for name in args.datasets or REAL_DATASETS:
        try:
            X, y, Xte, _ = load_real(name)
        except Exception as e:
            print(f"skipping {name}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        timings = time_both(
            orig_cls, new_cls, X, y, Xte, args.random_state, args.repeats
        )
        for label in ("original", "grouped"):
            fit_t, tr_t, shapes = timings[label]
            rows.append(
                dict(
                    dataset=name,
                    n_cases_train=X.shape[0],
                    n_cases_test=Xte.shape[0],
                    n_timepoints=X.shape[-1],
                    n_features=shapes[0][1],
                    implementation=label,
                    fit_time=fit_t,
                    transform_time=tr_t,
                )
            )
            print(f"{name:20s} {label:9s} fit={fit_t:.3f}s transform={tr_t:.3f}s")
    _write_results(rows, args.results_dir, "speed.csv")


def cmd_scaling(args):
    warmup()
    orig_cls, new_cls = _load_original_cls(), _load_new_cls()
    rows = []
    for name in args.configs or list(SYNTHETIC_CONFIGS):
        n_cases, n_timepoints, n_classes = SYNTHETIC_CONFIGS[name]
        X, y, Xte, _ = make_synthetic(n_cases, n_timepoints, n_classes)
        timings = time_both(
            orig_cls, new_cls, X, y, Xte, args.random_state, args.repeats
        )
        for label in ("original", "grouped"):
            fit_t, tr_t, shapes = timings[label]
            rows.append(
                dict(
                    config=name,
                    n_cases=n_cases,
                    n_timepoints=n_timepoints,
                    n_classes=n_classes,
                    n_features=shapes[0][1],
                    implementation=label,
                    fit_time=fit_t,
                    transform_time=tr_t,
                )
            )
            print(f"{name:10s} {label:9s} fit={fit_t:.3f}s transform={tr_t:.3f}s")
    _write_results(rows, args.results_dir, "scaling.csv")


def cmd_memory(args):
    warmup()  # populate the on-disk numba cache before spawning subprocesses
    rows = []
    for name in args.configs or list(SYNTHETIC_CONFIGS):
        n_cases, n_timepoints, n_classes = SYNTHETIC_CONFIGS[name]
        for impl in ("original", "grouped"):
            peak_kb, fit_t = _measure_memory_subprocess(impl, name, args.random_state)
            rows.append(
                dict(
                    config=name,
                    n_cases=n_cases,
                    n_timepoints=n_timepoints,
                    n_classes=n_classes,
                    implementation=impl,
                    peak_rss_kb=peak_kb,
                    fit_time=fit_t,
                )
            )
            print(
                f"{name:10s} {impl:9s} "
                f"peak_rss={peak_kb / 1024:.1f} MiB fit={fit_t:.3f}s"
            )
    _write_results(rows, args.results_dir, "memory.csv")


PARALLEL_CONFIGS = ["medium-a", "large-a", "large-b"]


def cmd_parallel(args):
    """Time and peak RSS for n_jobs in args.n_jobs, both implementations.

    Rows for the (config, n_jobs) pairs run here replace any already in
    results/parallel.csv, so the run can be split into several invocations.
    """
    warmup()
    orig_cls, new_cls = _load_original_cls(), _load_new_cls()
    rows = []
    for name in args.configs or PARALLEL_CONFIGS:
        n_cases, n_timepoints, n_classes = SYNTHETIC_CONFIGS[name]
        X, y, Xte, _ = make_synthetic(n_cases, n_timepoints, n_classes)
        for n_jobs in args.n_jobs:
            timings = time_both(
                orig_cls, new_cls, X, y, Xte, args.random_state, args.repeats, n_jobs
            )
            for label in ("original", "grouped"):
                fit_t, tr_t, _ = timings[label]
                peak_kb, _ = _measure_memory_subprocess(
                    label, name, args.random_state, n_jobs
                )
                rows.append(
                    dict(
                        config=name,
                        n_cases=n_cases,
                        n_timepoints=n_timepoints,
                        n_classes=n_classes,
                        n_jobs=n_jobs,
                        implementation=label,
                        fit_time=fit_t,
                        transform_time=tr_t,
                        peak_rss_kb=peak_kb,
                    )
                )
                print(
                    f"{name:10s} n_jobs={n_jobs} {label:9s} fit={fit_t:.3f}s "
                    f"transform={tr_t:.3f}s peak_rss={peak_kb / 1024:.1f} MiB",
                    flush=True,
                )
    new = pd.DataFrame(rows)
    path = Path(args.results_dir) / "parallel.csv"
    if path.exists():
        old = pd.read_csv(path)
        keys = set(zip(new["config"], new["n_jobs"]))
        keep = [(c, j) not in keys for c, j in zip(old["config"], old["n_jobs"])]
        new = pd.concat([old[keep], new], ignore_index=True)
    new = new.sort_values(["config", "n_jobs", "implementation"])
    _write_results(new.to_dict("records"), args.results_dir, "parallel.csv")


def _measure_memory_subprocess(impl, config_name, random_state, n_jobs=1):
    """Peak RSS of one fit_transform+transform, in a fresh subprocess.

    Measured with GNU ``time -v``. ``gtime`` is preferred when on the PATH (macOS,
    after ``brew install gnu-time``: the BSD ``/usr/bin/time`` has no ``-v``),
    otherwise ``/usr/bin/time`` (GNU on most Linux distributions).
    """
    script = HERE / "_memory_worker.py"
    time_cmd = shutil.which("gtime") or "/usr/bin/time"
    result = subprocess.run(
        [
            time_cmd,
            "-v",
            sys.executable,
            str(script),
            impl,
            config_name,
            str(random_state),
            str(n_jobs),
        ],
        capture_output=True,
        text=True,
    )
    peak_kb = None
    for line in result.stderr.splitlines():
        if "Maximum resident set size" in line:
            peak_kb = int(line.strip().split()[-1])
    if peak_kb is None:
        raise RuntimeError(
            "could not parse `time -v` output -- is GNU time installed? "
            "(see this function's docstring)\n" + result.stderr
        )
    fit_t = json.loads(result.stdout)["fit_time"]
    return peak_kb, fit_t


def _write_results(rows, results_dir, filename):
    """Write rows, replacing the rows of the same runs already in the file.

    A run is identified by its dataset or config, n_jobs (if any) and
    implementation, so a command can be split into several invocations.
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    path = results_dir / filename
    if path.exists():
        old = pd.read_csv(path)
        keys = [
            k
            for k in ("dataset", "config", "n_jobs", "implementation")
            if k in df.columns
        ]
        merged = old.merge(df[keys], on=keys, how="left", indicator=True)
        df = pd.concat([old[merged["_merge"] == "left_only"], df], ignore_index=True)
    df.to_csv(path, index=False)
    print(f"wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_speed = sub.add_parser("speed", help="real UCR/UEA datasets")
    p_speed.add_argument("--datasets", nargs="+", default=None)
    p_speed.add_argument("--repeats", type=int, default=3)
    p_speed.add_argument("--random-state", type=int, default=7)
    p_speed.add_argument("--results-dir", default="results")
    p_speed.set_defaults(func=cmd_speed)

    p_scaling = sub.add_parser("scaling", help="synthetic data, growing size")
    p_scaling.add_argument(
        "--configs", nargs="+", default=None, choices=list(SYNTHETIC_CONFIGS)
    )
    p_scaling.add_argument("--repeats", type=int, default=3)
    p_scaling.add_argument("--random-state", type=int, default=7)
    p_scaling.add_argument("--results-dir", default="results")
    p_scaling.set_defaults(func=cmd_scaling)

    p_memory = sub.add_parser("memory", help="peak RSS, original vs grouped")
    p_memory.add_argument(
        "--configs", nargs="+", default=None, choices=list(SYNTHETIC_CONFIGS)
    )
    p_memory.add_argument("--random-state", type=int, default=7)
    p_memory.add_argument("--results-dir", default="results")
    p_memory.set_defaults(func=cmd_memory)

    p_parallel = sub.add_parser("parallel", help="n_jobs > 1, time and peak RSS")
    p_parallel.add_argument(
        "--configs", nargs="+", default=None, choices=list(SYNTHETIC_CONFIGS)
    )
    p_parallel.add_argument("--n-jobs", nargs="+", type=int, default=[1, 2, 4])
    p_parallel.add_argument("--repeats", type=int, default=3)
    p_parallel.add_argument("--random-state", type=int, default=7)
    p_parallel.add_argument("--results-dir", default="results")
    p_parallel.set_defaults(func=cmd_parallel)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
