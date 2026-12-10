"""D0: QBER threshold, and D1: XGBoost on the current window."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .base import Detector, as_float, check_input, feature_columns

XGB_PARAMS = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                  colsample_bytree=0.8, tree_method="hist", n_jobs=1, eval_metric="logloss")
EARLY_STOPPING_ROUNDS = 30
QBER_ABORT = 0.11


class QberThreshold(Detector):
    """D0: score = QBER of the window. The standard BB84 alarm is qber > 0.11."""

    name = "qber_threshold"
    history = 1
    supervised = False

    def fit(self, X, y, X_val=None, y_val=None):
        check_input(X)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        check_input(X)
        return X["qber"].to_numpy(dtype=float)


def fit_xgb(A: np.ndarray, y: np.ndarray, A_val: Optional[np.ndarray], y_val: Optional[np.ndarray],
            seed: int):
    from xgboost import XGBClassifier

    early = A_val is not None and y_val is not None and len(np.unique(y_val)) > 1
    model = XGBClassifier(**XGB_PARAMS, random_state=seed,
                          early_stopping_rounds=EARLY_STOPPING_ROUNDS if early else None)
    if early:
        model.fit(A, y, eval_set=[(A_val, y_val)], verbose=False)
    else:
        model.fit(A, y, verbose=False)
    return model


class XGBWindow(Detector):
    """D1: XGBoost on the current window's FEATURE_COLUMNS (control for D2: no history).

    Hyperparameters fixed: n_estimators=300, max_depth=4, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, early stopping on validation (30 rounds).
    NaN is passed to XGBoost as missing.
    """

    name = "xgb_window"
    history = 1

    def fit(self, X, y, X_val=None, y_val=None):
        check_input(X)
        self.cols = feature_columns(X)
        A_val = as_float(X_val, self.cols) if X_val is not None else None
        self.model = fit_xgb(as_float(X, self.cols), np.asarray(y, int), A_val,
                             None if y_val is None else np.asarray(y_val, int), self.seed)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        check_input(X)
        return self.model.predict_proba(as_float(X, self.cols))[:, 1]
