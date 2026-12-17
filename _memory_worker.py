"""Standalone worker for benchmark.py's `memory` command.

Runs ONE implementation's fit_transform+transform on one synthetic config
and prints its fit time (and output shape) as JSON. Peak RSS is measured by
the caller via `time -v` wrapping this whole process, not by this script.
"""

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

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


def make_synthetic(n_cases, n_timepoints, n_classes, random_state=123):
    rng = np.random.RandomState(random_state)
    y = rng.randint(0, n_classes, size=n_cases)
    X = rng.randn(n_cases, 1, n_timepoints).astype(np.float64)
    for c in range(n_classes):
        X[y == c] += c * 0.5
    Xte = rng.randn(max(20, n_cases // 4), 1, n_timepoints).astype(np.float64)
    return X, y, Xte


def main():
    impl, config_name, random_state = sys.argv[1], sys.argv[2], int(sys.argv[3])
    n_jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 1

    # imported lazily, and only for SYNTHETIC_CONFIGS, so this script has no
    # other dependency on benchmark.py's own (possibly heavier) imports
    from benchmark import SYNTHETIC_CONFIGS

    n_cases, n_timepoints, n_classes = SYNTHETIC_CONFIGS[config_name]
    X, y, Xte = make_synthetic(n_cases, n_timepoints, n_classes)

    if impl == "original":
        spec = importlib.util.spec_from_file_location("_orig_weasel_v2", ORIGINAL_PATH)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_orig_weasel_v2"] = mod
        spec.loader.exec_module(mod)
        cls = mod.WEASELTransformerV2
    else:
        from aeon.classification.dictionary_based._weasel_v2 import (
            WEASELTransformerV2 as cls,
        )

    clf = cls(random_state=random_state, n_jobs=n_jobs)
    t0 = time.perf_counter()
    w_tr = clf.fit_transform(X, y)
    clf.transform(Xte)
    fit_time = time.perf_counter() - t0
    print(json.dumps({"fit_time": fit_time, "shape": list(w_tr.shape)}))


if __name__ == "__main__":
    main()
