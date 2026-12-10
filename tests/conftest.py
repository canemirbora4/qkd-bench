"""Shared helpers. Every test compares simulation output with a closed-form expectation."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")   # see qkd_bench/detectors/__init__.py

import numpy as np
import pytest

from qkd_bench import ScenarioConfig, run_scenario, updated

# Small, fast link: 25 km, efficient detector, no dark counts, dead time or
# afterpulsing, no decoys. Click probability per pulse = 1 - exp(-0.5 * 0.316 * 0.5) = 0.0761.
FAST = {
    "link.distance_km": 25.0,
    "detector.efficiency": 0.5,
    "detector.dark_count_rate": 0.0,
    "detector.dead_time_ns": 0.0,
    "detector.afterpulse_prob": 0.0,
    "source.decoy_enabled": False,
    "window.n_windows": 4,
    "window.pulses_per_batch": 20_000,
    "window.batches_per_window": 5,
}

T_25KM = 10 ** (-0.2 * 25 / 10)
P_CLICK_FAST = 1 - np.exp(-0.5 * T_25KM * 0.5)
M_FAST = 0.5 * T_25KM * 0.5          # mean photons per pulse that reach and trigger Bob


def single_click_qber(e: float, m: float = M_FAST) -> float:
    """QBER when each photon errs independently with probability e and double clicks are discarded.

    With Poisson photon number n (mean m), a single click is wrong only if all n
    detected photons went to the wrong detector: sum_n P(n) e^n = e^-m (e^{me} - 1).
    Slightly below e, because multi-photon pulses turn some errors into double clicks.
    """
    wrong = np.expm1(m * e)
    right = np.expm1(m * (1 - e))
    return float(wrong / (wrong + right))


def fast_cfg(name="test", seed=1, **overrides) -> ScenarioConfig:
    cfg = updated(ScenarioConfig(name=name, seed=seed), **FAST)
    return updated(cfg, **overrides) if overrides else cfg


WEIGHT = {"qber": "sifted_bits", "qber_z": "sifted_z", "qber_x": "sifted_x"}


def pooled(result, key="qber"):
    """Error rate pooled over all windows of a run (weighted by the bits behind it)."""
    w = WEIGHT[key]
    n = sum(r[w] for r in result.rows)
    return sum(r[key] * r[w] for r in result.rows) / n


def mean(result, key):
    return float(np.mean([r[key] for r in result.rows]))


@pytest.fixture(scope="session")
def baseline():
    return run_scenario(fast_cfg("baseline"))


class FixedAngleRng:
    """Wraps a Generator but returns angle 0 (H polarization) from uniform()."""

    def __init__(self, rng):
        self._rng = rng

    def uniform(self, low=0.0, high=1.0, size=None):
        return np.zeros(size) if size is not None else 0.0

    def __getattr__(self, name):
        return getattr(self._rng, name)
