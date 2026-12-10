"""Detection metrics: AUC, threshold calibration, TPR/FAR, episode detection and delay."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

TARGET_FAR = 0.01


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """ROC AUC (probability that an attacked window scores above an honest one; ties count half)."""
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def threshold_at_far(honest_scores: np.ndarray, far: float = TARGET_FAR) -> float:
    """Alarm threshold: the (1 - far) quantile of honest scores; an alarm is score > threshold."""
    return float(np.quantile(np.asarray(honest_scores, float), 1 - far))


def rates(y: np.ndarray, alarm: np.ndarray) -> tuple[float, float]:
    """(TPR on attacked windows, FAR on honest windows)."""
    y = np.asarray(y, bool)
    alarm = np.asarray(alarm, bool)
    tpr = float(alarm[y].mean()) if y.any() else float("nan")
    far = float(alarm[~y].mean()) if (~y).any() else float("nan")
    return tpr, far


def episodes(runs: pd.DataFrame, alarm: np.ndarray) -> tuple[int, int, list[int]]:
    """Episodes = maximal runs of consecutive attacked windows inside one run.

    runs: columns scenario, seed, window, is_attack (one row per window).
    Returns (number of episodes, episodes with at least one alarm, delays in windows from
    the episode start to its first alarm, for detected episodes).
    """
    df = runs[["scenario", "seed", "window", "is_attack"]].copy()
    df["alarm"] = np.asarray(alarm, bool)
    n, detected, delays = 0, 0, []
    for _, g in df.sort_values(["scenario", "seed", "window"]).groupby(["scenario", "seed"], sort=False):
        att = g["is_attack"].to_numpy(bool)
        al = g["alarm"].to_numpy(bool)
        i = 0
        while i < len(att):
            if not att[i]:
                i += 1
                continue
            j = i
            while j < len(att) and att[j]:
                j += 1
            n += 1
            hits = np.flatnonzero(al[i:j])
            if len(hits):
                detected += 1
                delays.append(int(hits[0]))
            i = j
    return n, detected, delays


def window_metrics(frame: pd.DataFrame, scores: np.ndarray, threshold: float) -> dict:
    """All metrics for one detector on one test set at a given threshold."""
    y = frame["is_attack"].to_numpy(bool)
    alarm = np.asarray(scores) > threshold
    tpr, far = rates(y, alarm)
    n_ep, det, delays = episodes(frame, alarm)
    return {
        "auc": auc(y, scores),
        "tpr": tpr,
        "far": far,
        "episode_detection": det / n_ep if n_ep else float("nan"),
        "median_delay": float(np.median(delays)) if delays else float("nan"),
        "threshold": threshold,
    }


def per_attack_tpr(frame: pd.DataFrame, scores: np.ndarray, threshold: float) -> dict[str, tuple[int, float]]:
    """attack label -> (attacked windows, TPR)."""
    alarm = np.asarray(scores) > threshold
    out = {}
    att = frame["is_attack"].to_numpy(bool)
    labels = frame["attack"].to_numpy()
    for a in sorted(set(labels[att])):
        m = att & (labels == a)
        out[a] = (int(m.sum()), float(alarm[m].mean()))
    return out
