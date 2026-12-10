"""Attack detectors behind one interface (see base.Detector).

ML libraries (xgboost, torch, scikit-learn) are imported only when a model is fit, so
the core package works without the `ml` extra.
"""

from __future__ import annotations

from .base import Detector
from .simple import QberThreshold, XGBWindow

DETECTORS: dict[str, type[Detector]] = {
    QberThreshold.name: QberThreshold,
    XGBWindow.name: XGBWindow,
}


def make(name: str, seed: int = 0) -> Detector:
    try:
        cls = DETECTORS[name]
    except KeyError:
        raise KeyError(f"unknown detector {name!r}; choose from {sorted(DETECTORS)}") from None
    return cls(seed=seed)


__all__ = ["Detector", "DETECTORS", "make", "QberThreshold", "XGBWindow"]
