"""Common detector interface and helpers.

A detector sees only ID_COLUMNS + FEATURE_COLUMNS. `scenario` and `seed` may be used
only to group windows into runs (they are never model inputs), and a score for window k
may use windows 0..k of the same run, never later ones.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import pandas as pd

from ..columns import FEATURE_COLUMNS, ID_COLUMNS

RUN_KEYS = ["scenario", "seed"]


class Detector(ABC):
    name: str = ""
    history: int = 1          # windows used per score, current one included
    supervised: bool = True   # False: fit uses only honest windows (y == 0)

    def __init__(self, seed: int = 0):
        self.seed = int(seed)

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: np.ndarray,
            X_val: Optional[pd.DataFrame] = None, y_val: Optional[np.ndarray] = None) -> "Detector":
        ...

    @abstractmethod
    def score(self, X: pd.DataFrame) -> np.ndarray:
        """One float per row of X, same row order; higher = more likely attack."""


def check_input(X: pd.DataFrame) -> None:
    allowed = set(ID_COLUMNS) | set(FEATURE_COLUMNS)
    extra = [c for c in X.columns if c not in allowed]
    if extra:
        raise ValueError(f"detectors accept only ID and feature columns; got {extra}")


def feature_columns(X: pd.DataFrame) -> list[str]:
    """The feature columns present in X, in FEATURE_COLUMNS order."""
    return [c for c in FEATURE_COLUMNS if c in X.columns]


def run_order(X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row order that groups runs and sorts windows inside a run.

    Returns (order, run_id, run_start): X.iloc[order] is grouped by (scenario, seed)
    and sorted by window; run_id[i] numbers the run of sorted row i; run_start[i] is
    the sorted position of the first window of that run.
    """
    keys = X[RUN_KEYS].astype(str).agg("\x1f".join, axis=1).to_numpy()
    order = np.lexsort((X["window"].to_numpy(), keys))
    sorted_keys = keys[order]
    new_run = np.r_[True, sorted_keys[1:] != sorted_keys[:-1]]
    run_id = np.cumsum(new_run) - 1
    starts = np.flatnonzero(new_run)
    run_start = starts[run_id]
    return order, run_id, run_start


def unsort(values: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Put values computed in sorted order back into the original row order."""
    out = np.empty_like(values)
    out[order] = values
    return out


class Standardizer:
    """Median imputation and z-scoring, fit on the training set only."""

    def fit(self, A: np.ndarray) -> "Standardizer":
        self.median = np.nanmedian(A, axis=0)
        self.median = np.where(np.isnan(self.median), 0.0, self.median)
        filled = np.where(np.isnan(A), self.median, A)
        self.mean = filled.mean(axis=0)
        std = filled.std(axis=0)
        self.std = np.where(std > 0, std, 1.0)
        return self

    def transform(self, A: np.ndarray) -> np.ndarray:
        filled = np.where(np.isnan(A), self.median, A)
        return (filled - self.mean) / self.std


def as_float(X: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return X[cols].to_numpy(dtype=float)
