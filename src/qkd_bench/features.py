"""Window features computed from the count table.

These are the observables an operator (and a detector) could compute from the
data Alice and Bob already have. The raw count tables are saved too, so other
feature sets can be derived later.

Feature groups
  rates     click rate, double-click rate, detector balance
  qber      overall and per basis (single clicks, as BB84 reports), per intensity class
  decoy     gains per class, asymptotic single-photon bounds and key rate, per window
            and pooled over the last ROLL_SPAN windows (per-window values are noisy)
  discarded correlation between Alice's bit and Bob's result when bases differ
  timing    inter-click interval histogram (normalized)

Decoy conventions (Ma, Qi, Zhao, Lo, PRA 72, 012326, 2005): the gain Q of a class
counts every click, double clicks included; its error rate E follows the
squashing model, where a double click is assigned a random bit (half an error).
`skr_asym` is the asymptotic secret key rate in bits per signal pulse, with
basis-sifting factor 1/2 and error-correction efficiency f = 1.16.
"""

from __future__ import annotations

import numpy as np

from .logger import OUT_D0, OUT_D1, OUT_DOUBLE, OUT_NONE, sifted_counts
from .protocol import N_ICI_BINS

CLASS_NAMES = ("signal", "decoy", "vacuum")
EC_EFFICIENCY = 1.16
ROLL_SPAN = 5
DECOY_KEYS = ("y0", "y1_lower", "e1_upper", "skr_asym")


def h2(p: float) -> float:
    if p <= 0 or p >= 1:
        return 0.0
    return float(-p * np.log2(p) - (1 - p) * np.log2(1 - p))


def _ratio(a, b) -> float:
    return float(a / b) if b else float("nan")


def _basis_qber(c, basis: int) -> tuple[float, int]:
    m = c[basis, basis]
    ok = m[0, OUT_D0] + m[1, OUT_D1]
    err = m[0, OUT_D1] + m[1, OUT_D0]
    return _ratio(err, ok + err), int(ok + err)


def _discarded_corr(c, a_basis: int, b_basis: int) -> float:
    """2 * P(Bob's result equals Alice's bit) - 1 over rounds with different bases."""
    m = c[a_basis, b_basis]
    agree = m[0, OUT_D0] + m[1, OUT_D1]
    disagree = m[0, OUT_D1] + m[1, OUT_D0]
    n = agree + disagree
    return float(2 * agree / n - 1) if n else float("nan")


def class_stats(counts: np.ndarray) -> tuple[list[float], list[float], list[float]]:
    """Per intensity class: gain (all clicks), single-click QBER, squashed QBER."""
    gains, qbers, squashed = [], [], []
    for ck in counts:
        n_k = ck.sum()
        out_k = ck.sum(axis=(0, 1, 2))
        gains.append(_ratio(n_k - out_k[OUT_NONE], n_k))
        ok, err, dbl = sifted_counts(ck)
        qbers.append(_ratio(err, ok + err))
        squashed.append(_ratio(err + 0.5 * dbl, ok + err + dbl))
    return gains, qbers, squashed


def decoy_bounds(mus, gains, qbers) -> dict:
    """Asymptotic vacuum + weak decoy estimates (Ma, Qi, Zhao, Lo, PRA 72, 012326, 2005).

    mus = (mu, nu, 0); gains and qbers per class, qbers in the squashing convention.
    """
    mu, nu = mus[0], mus[1]
    if mus[2] != 0:
        raise ValueError("decoy_bounds needs a vacuum class with mu = 0")
    q_mu, q_nu, y0 = gains[0], gains[1], gains[2]
    e_mu, e_nu = qbers[0], qbers[1]
    out = {"y0": y0, "y1_lower": np.nan, "e1_upper": np.nan, "skr_asym": np.nan}
    if not np.all(np.isfinite([q_mu, q_nu, y0, e_mu, e_nu])) or nu <= 0 or mu <= nu:
        return out
    y1 = mu / (mu * nu - nu ** 2) * (q_nu * np.exp(nu) - q_mu * np.exp(mu) * nu ** 2 / mu ** 2
                                     - (mu ** 2 - nu ** 2) / mu ** 2 * y0)
    y1 = max(float(y1), 0.0)
    out["y1_lower"] = y1
    if y1 <= 0:
        out["e1_upper"] = 0.5          # no single-photon yield can be certified
        out["skr_asym"] = 0.0
        return out
    e1 = (e_nu * q_nu * np.exp(nu) - 0.5 * y0) / (y1 * nu)
    e1 = float(np.clip(e1, 0.0, 0.5))
    out["e1_upper"] = e1
    q1 = y1 * mu * np.exp(-mu)
    rate = 0.5 * (-q_mu * EC_EFFICIENCY * h2(e_mu) + q1 * (1 - h2(e1)))
    out["skr_asym"] = max(float(rate), 0.0)
    return out


def decoy_features(counts: np.ndarray, mus) -> dict:
    gains, _, squashed = class_stats(counts)
    return decoy_bounds(list(mus), gains, squashed)


def window_features(counts: np.ndarray, ici: np.ndarray, mus) -> dict:
    """counts: [class, a_basis, b_basis, a_bit, outcome] for one window."""
    n_classes = counts.shape[0]
    c = counts.sum(axis=0)
    pulses = int(c.sum())
    by_out = c.sum(axis=(0, 1, 2))
    singles = int(by_out[OUT_D0] + by_out[OUT_D1])
    doubles = int(by_out[OUT_DOUBLE])
    clicks = singles + doubles

    ok, err, _ = sifted_counts(c)
    qz, nz = _basis_qber(c, 0)
    qx, nx = _basis_qber(c, 1)
    f = {
        "pulses": pulses,
        "clicks": clicks,
        "click_rate": _ratio(clicks, pulses),
        "double_click_rate": _ratio(doubles, clicks),
        "d1_share": _ratio(by_out[OUT_D1], singles),
        "sifted_bits": ok + err,
        "qber": _ratio(err, ok + err),
        "qber_z": qz,
        "qber_x": qx,
        "sifted_z": nz,
        "sifted_x": nx,
        "corr_zx": _discarded_corr(c, 0, 1),
        "corr_xz": _discarded_corr(c, 1, 0),
    }

    gains, qbers, _ = class_stats(counts)
    names = CLASS_NAMES if n_classes == 3 else ("signal",)
    for k, name in enumerate(names):
        f[f"gain_{name}"] = gains[k]
        f[f"qber_{name}"] = qbers[k]
        f[f"pulses_{name}"] = int(counts[k].sum())
    if n_classes == 3:
        f.update(decoy_features(counts, mus))

    total = ici.sum()
    for i in range(N_ICI_BINS):
        f[f"ici_{i}"] = _ratio(ici[i], total)
    f["ici_short"] = _ratio(ici[:5].sum(), total)     # gaps of at most 16 slots
    return f


def rolling_decoy_features(counts: np.ndarray, mus, span: int = ROLL_SPAN) -> list[dict]:
    """Decoy estimates pooled over windows max(0, k-span+1) .. k (all public by window k+1)."""
    out = []
    for k in range(len(counts)):
        pooled = counts[max(0, k - span + 1):k + 1].sum(axis=0)
        out.append({f"{key}_r{span}": v for key, v in decoy_features(pooled, mus).items()})
    return out
