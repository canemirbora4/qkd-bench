"""Per-window pulse statistics.

Storing every pulse is too heavy (about a million pulses per window), so for
each window we keep a full count table instead:

    counts[window, intensity class, Alice basis, Bob basis, Alice bit, outcome]

outcome: 0 = no click, 1 = only detector 0, 2 = only detector 1, 3 = double click.

Every window-level statistic (per-basis QBER, decoy yields, double-click rate,
correlations in discarded rounds, ...) can be computed from this table, so new
detectors can define new features later without re-running the simulation.
An inter-click interval histogram is kept as well for timing signatures
(afterpulsing, dead time).

Public QBER. When a window is complete, its sifted QBER counts as disclosed one
classical delay after Bob logged the last batch (the time the announcement
needs to reach Alice's side, where Eve sits). Adaptive attackers may only read
windows disclosed before they act.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .protocol import N_ICI_BINS

OUT_NONE, OUT_D0, OUT_D1, OUT_DOUBLE = 0, 1, 2, 3


def sifted_counts(c: np.ndarray) -> tuple[int, int, int]:
    """(correct, wrong, double) clicks with matched bases. c: [a_basis, b_basis, a_bit, outcome]."""
    ok = err = dbl = 0
    for b in (0, 1):
        m = c[b, b]
        ok += m[0, OUT_D0] + m[1, OUT_D1]
        err += m[0, OUT_D1] + m[1, OUT_D0]
        dbl += m[:, OUT_DOUBLE].sum()
    return int(ok), int(err), int(dbl)


def sifted_qber(counts: np.ndarray) -> float:
    """QBER over sifted single clicks of all intensity classes (what BB84 reports)."""
    ok, err, _ = sifted_counts(counts.sum(axis=0))
    n = ok + err
    return float(err / n) if n else float("nan")


class PulseLogger:
    def __init__(self, clock, n_classes: int, disclosure_delay_ps: int = 0):
        self.clock = clock
        self.n_windows = clock.n_windows
        self.disclosure_delay_ps = int(disclosure_delay_ps)
        self.shape = (n_classes, 2, 2, 2, 4)
        self.size = int(np.prod(self.shape))
        self.counts = np.zeros((self.n_windows,) + self.shape, dtype=np.int64)
        self.ici = np.zeros((self.n_windows, N_ICI_BINS), dtype=np.int64)
        self.batches = np.zeros(self.n_windows, dtype=np.int64)
        self.public_qber = np.full(self.n_windows, np.nan)
        self.disclosed_at = np.full(self.n_windows, np.iinfo(np.int64).max, dtype=np.int64)
        self.out_of_window_batches = 0

    def add_batch(self, t_alice, classes, a_basis, a_bit, b_basis, c0, c1, ici, t_log: int) -> None:
        k = self.clock.window_of(t_alice)
        if not 0 <= k < self.n_windows:
            self.out_of_window_batches += 1
            return
        outcome = np.where(c0 & c1, OUT_DOUBLE, np.where(c0, OUT_D0, np.where(c1, OUT_D1, OUT_NONE)))
        idx = np.ravel_multi_index(
            (classes.astype(np.int64), a_basis.astype(np.int64), b_basis.astype(np.int64),
             a_bit.astype(np.int64), outcome), self.shape)
        self.counts[k] += np.bincount(idx, minlength=self.size).reshape(self.shape)
        self.ici[k] += ici
        self.batches[k] += 1
        if self.batches[k] == self.clock.batches_per_window:
            self.public_qber[k] = sifted_qber(self.counts[k])
            self.disclosed_at[k] = t_log + self.disclosure_delay_ps

    def latest_public_qber(self, before: int, now: int) -> Optional[tuple[int, float]]:
        """Most recent window j < before whose QBER was disclosed by time `now`."""
        ok = (self.disclosed_at[:before] <= now) & ~np.isnan(self.public_qber[:before])
        done = np.flatnonzero(ok)
        if len(done) == 0:
            return None
        j = int(done[-1])
        return j, float(self.public_qber[j])

    def complete(self) -> np.ndarray:
        return self.batches == self.clock.batches_per_window
