"""Bit-identical check: the grouped WEASELTransformerV2 (feature_selection=
"chi2_top_k") against the unmodified implementation, run side by side in
the same process via a file-based import of the original.

Run via `make test` (needs `make original` first, to fetch the unmodified
source into external/aeon-original/).
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent.parent
ORIGINAL_PATH = (
    HERE
    / "external"
    / "aeon-original"
    / "aeon"
    / "classification"
    / "dictionary_based"
    / "_weasel_v2.py"
)


def _load_original_cls():
    if not ORIGINAL_PATH.exists():
        pytest.skip(f"{ORIGINAL_PATH} not found -- run `make original` first")
    spec = importlib.util.spec_from_file_location("_orig_weasel_v2", ORIGINAL_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_orig_weasel_v2"] = mod
    spec.loader.exec_module(mod)
    return mod.WEASELTransformerV2


def _make_synthetic(n_cases, n_timepoints, n_classes, random_state=123):
    rng = np.random.RandomState(random_state)
    y = rng.randint(0, n_classes, size=n_cases)
    X = rng.randn(n_cases, 1, n_timepoints).astype(np.float64)
    for c in range(n_classes):
        X[y == c] += c * 0.5
    Xte = rng.randn(max(20, n_cases // 4), 1, n_timepoints).astype(np.float64)
    return X, y, Xte


def _assert_identical(orig_cls, new_cls, X, y, Xte, new_n_jobs=1, **params):
    orig = orig_cls(random_state=7, n_jobs=1, **params)
    w_tr_o = orig.fit_transform(X, y)
    w_te_o = orig.transform(Xte)

    new = new_cls(random_state=7, n_jobs=new_n_jobs, **params)
    w_tr_n = new.fit_transform(X, y)
    w_te_n = new.transform(Xte)

    assert w_tr_o.dtype == w_tr_n.dtype
    assert w_te_o.dtype == w_te_n.dtype
    np.testing.assert_array_equal(w_tr_o, w_tr_n)
    np.testing.assert_array_equal(w_te_o, w_te_n)


SYNTHETIC_CONFIGS = [
    # name, n_cases, n_timepoints, n_classes -- spans the small/medium/large
    # ensemble-size regimes (see WEASELTransformerV2's own thresholds)
    ("small", 80, 60, 2),
    ("small-many-classes", 200, 40, 4),
    ("medium", 280, 50, 2),
    ("large", 300, 150, 3),
]


@pytest.mark.parametrize("name,n_cases,n_timepoints,n_classes", SYNTHETIC_CONFIGS)
def test_matches_original_synthetic(name, n_cases, n_timepoints, n_classes):
    from aeon.classification.dictionary_based._weasel_v2 import WEASELTransformerV2

    orig_cls = _load_original_cls()
    X, y, Xte = _make_synthetic(n_cases, n_timepoints, n_classes)
    _assert_identical(orig_cls, WEASELTransformerV2, X, y, Xte)


@pytest.mark.parametrize("name", ["ArrowHead", "GunPoint", "ItalyPowerDemand"])
def test_matches_original_real(name):
    from aeon.classification.dictionary_based._weasel_v2 import WEASELTransformerV2
    from aeon.datasets import load_classification

    orig_cls = _load_original_cls()
    try:
        X, y = load_classification(name, split="train")
        Xte, _ = load_classification(name, split="test")
    except Exception as e:
        pytest.skip(f"could not load {name}: {type(e).__name__}: {e}")

    _assert_identical(orig_cls, WEASELTransformerV2, X, y, Xte)


NON_DEFAULT_PARAMS = [
    dict(norm_options=(True,)),
    dict(norm_options=(True, False)),
    dict(word_lengths=(4, 6)),
    dict(use_first_differences=(False,)),
    dict(min_window=6),
    dict(max_feature_count=500),
]


@pytest.mark.parametrize("params", NON_DEFAULT_PARAMS, ids=str)
def test_matches_original_non_default_params(params):
    from aeon.classification.dictionary_based._weasel_v2 import WEASELTransformerV2

    orig_cls = _load_original_cls()
    X, y, Xte = _make_synthetic(80, 60, 2)
    _assert_identical(orig_cls, WEASELTransformerV2, X, y, Xte, **params)


@pytest.mark.parametrize("n_jobs", [2, 4, -1])
@pytest.mark.parametrize("name,n_cases,n_timepoints,n_classes", SYNTHETIC_CONFIGS[::2])
def test_matches_original_parallel(n_jobs, name, n_cases, n_timepoints, n_classes):
    """The grouped path with n_jobs > 1 matches the original with n_jobs=1."""
    from aeon.classification.dictionary_based._weasel_v2 import WEASELTransformerV2

    orig_cls = _load_original_cls()
    X, y, Xte = _make_synthetic(n_cases, n_timepoints, n_classes)
    _assert_identical(orig_cls, WEASELTransformerV2, X, y, Xte, new_n_jobs=n_jobs)
