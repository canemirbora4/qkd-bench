"""Attack detectors behind one interface (see base.Detector).

ML libraries (xgboost, torch, scikit-learn) are imported only when a model is fit, so
the core package works without the `ml` extra.
"""

from __future__ import annotations

import os

# xgboost, torch and scikit-learn can each load their own OpenMP runtime (on macOS with
# pip wheels they do); several runtimes in one process crash unless OpenMP stays
# single-threaded. Our models run single-threaded anyway, for reproducibility.
os.environ.setdefault("OMP_NUM_THREADS", "1")

from .base import Detector  # noqa: E402
from .simple import QberThreshold, XGBWindow  # noqa: E402
from .temporal import IsolationForestDetector, LSTMDetector, XGBTemporal  # noqa: E402

DETECTORS: dict[str, type[Detector]] = {
    QberThreshold.name: QberThreshold,
    XGBWindow.name: XGBWindow,
    XGBTemporal.name: XGBTemporal,
    LSTMDetector.name: LSTMDetector,
    IsolationForestDetector.name: IsolationForestDetector,
}


def make(name: str, seed: int = 0) -> Detector:
    try:
        cls = DETECTORS[name]
    except KeyError:
        raise KeyError(f"unknown detector {name!r}; choose from {sorted(DETECTORS)}") from None
    return cls(seed=seed)


__all__ = ["Detector", "DETECTORS", "make", "QberThreshold", "XGBWindow", "XGBTemporal",
           "LSTMDetector", "IsolationForestDetector"]
