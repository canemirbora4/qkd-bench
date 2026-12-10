"""Detector interface: fit, score, row order, input columns, scenario names, causality."""

import numpy as np
import pandas as pd
import pytest

from qkd_bench import LABEL_COLUMNS
from qkd_bench.detectors import DETECTORS, make
from synthetic import synthetic_runs

for _mod in ("xgboost", "torch", "sklearn"):
    pytest.importorskip(_mod)


def fitted(name, seed=0):
    X, y = synthetic_runs(8, 15, seed=1)
    Xv, yv = synthetic_runs(4, 15, seed=2, prefix="val")
    det = make(name, seed)
    if hasattr(det, "max_epochs"):
        det.max_epochs = 2                     # keep the LSTM fast in tests
    if not det.supervised:
        keep = y == 0
        X, y = X[keep], y[keep]
    return det.fit(X, y, Xv, yv)


@pytest.mark.parametrize("name", sorted(DETECTORS))
def test_fit_and_score_one_finite_score_per_row_in_order(name):
    det = fitted(name)
    X, _ = synthetic_runs(5, 12, seed=3, prefix="test")
    s = det.score(X)
    assert s.shape == (len(X),) and np.all(np.isfinite(s))
    perm = np.random.default_rng(0).permutation(len(X))
    assert np.allclose(det.score(X.iloc[perm].reset_index(drop=True)), s[perm])


@pytest.mark.parametrize("name", sorted(DETECTORS))
def test_label_columns_are_rejected(name):
    det = make(name)
    X, y = synthetic_runs(4, 10)
    X = X.assign(is_attack=y)
    assert "is_attack" in LABEL_COLUMNS
    with pytest.raises(ValueError):
        det.fit(X, y)


@pytest.mark.parametrize("name", sorted(DETECTORS))
def test_scenario_names_do_not_change_scores(name):
    det = fitted(name)
    X, _ = synthetic_runs(5, 12, seed=3, prefix="test")
    renamed = X.copy()
    rng = np.random.default_rng(1)
    mapping = {s: f"x{rng.integers(1e9)}" for s in X["scenario"].unique()}
    renamed["scenario"] = renamed["scenario"].map(mapping)
    renamed["seed"] = renamed["seed"] + 977
    assert np.allclose(det.score(renamed), det.score(X))


@pytest.mark.parametrize("name", sorted(n for n, c in DETECTORS.items() if c.history > 1))
def test_scores_are_causal(name):
    det = fitted(name)
    X, _ = synthetic_runs(3, 14, seed=4, prefix="test")
    k = 6
    before = pd.Series(det.score(X), index=X.index)
    changed = X.copy()
    later = changed["window"] > k
    cols = [c for c in changed.columns if c not in ("scenario", "seed", "window", "macro_time_s")]
    changed.loc[later, cols] = changed.loc[later, cols] * 3 + 1
    after = pd.Series(det.score(changed), index=X.index)
    upto = X["window"] <= k
    assert np.allclose(before[upto], after[upto])
    assert not np.allclose(before[~upto], after[~upto])


def test_models_are_reproducible():
    for name in DETECTORS:
        X, _ = synthetic_runs(4, 10, seed=5, prefix="test")
        assert np.array_equal(fitted(name, seed=1).score(X), fitted(name, seed=1).score(X)), name
