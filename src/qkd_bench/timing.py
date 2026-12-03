"""Window clock and slow random processes.

Simulation time (picoseconds inside SeQUeNCe) and real "macro" time are kept
apart. A window is a block of consecutive pulses. Window k represents the link
at macro time k * macro_dt_s. Slow processes (drift, traffic, attack schedules)
are precomputed per window and held constant inside the window, which is
physically reasonable: a window lasts about a millisecond of link operation,
while drift and traffic change over seconds to hours.

Windows are separated by an idle gap in simulation time. Real windows are
macro_dt_s apart, so by the time window k starts, everything about window k-1
(including its QBER) is public. The gap reproduces that in simulation time:
it lasts long enough for the last batch of a window to be compared and its
QBER to reach Alice's side. It also stops dead time and afterpulses spilling
from one window into the next, which would be impossible seconds apart.
"""

from __future__ import annotations

import numpy as np

from .config import ScheduleConfig, WindowConfig

DAY_S = 86_400.0


class WindowClock:
    def __init__(self, frequency: float, win: WindowConfig):
        period = 1e12 / frequency
        if abs(period - round(period)) > 1e-9:
            raise ValueError(f"1e12/frequency must be an integer number of ps, got {period}")
        self.frequency = frequency
        self.period_ps = int(round(period))
        self.pulses_per_batch = win.pulses_per_batch
        self.batches_per_window = win.batches_per_window
        self.pulses_per_window = win.pulses_per_batch * win.batches_per_window
        self.batch_ps = self.pulses_per_batch * self.period_ps
        self.window_ps = self.pulses_per_window * self.period_ps
        self.n_windows = win.n_windows
        self.macro_dt_s = win.macro_dt_s
        self.gap_ps = 0
        self.t0: int | None = None          # first emission time at Alice (ps)

    def set_gap(self, gap_ps: int) -> None:
        if gap_ps < 0:
            raise ValueError("window gap must be >= 0")
        self.gap_ps = int(gap_ps)

    @property
    def window_period_ps(self) -> int:
        return self.window_ps + self.gap_ps

    def window_start(self, k: int) -> int:
        """Emission time at Alice of the first pulse of window k."""
        return self.t0 + k * self.window_period_ps

    def batch_start(self, j: int) -> int:
        """Emission time at Alice of the first pulse of global batch j."""
        k, b = divmod(j, self.batches_per_window)
        return self.window_start(k) + b * self.batch_ps

    def window_of(self, t_alice_ps: int) -> int:
        """Window index of a pulse emitted by Alice at `t_alice_ps` (-1 before start)."""
        if self.t0 is None or t_alice_ps < self.t0:
            return -1
        return int((t_alice_ps - self.t0) // self.window_period_ps)

    def end_time(self) -> int:
        """Emission time just after the last pulse of the last window."""
        return self.window_start(self.n_windows - 1) + self.window_ps

    def macro_time(self, k: int) -> float:
        return k * self.macro_dt_s

    def macro_times(self) -> np.ndarray:
        return np.arange(self.n_windows) * self.macro_dt_s


def _check_positive(name: str, value: float) -> None:
    if not value > 0:
        raise ValueError(f"{name} must be > 0, got {value}")


def ou_path(n: int, dt: float, sigma: float, tau: float, rng: np.random.Generator) -> np.ndarray:
    """Stationary Ornstein-Uhlenbeck samples at spacing dt (std sigma, correlation time tau).

    Exact discretisation: x[i+1] = a x[i] + sigma sqrt(1 - a^2) N(0, 1), a = exp(-dt / tau),
    with x[0] drawn from the stationary distribution. Always draws n normals, so the
    stream position does not depend on sigma.
    """
    if sigma < 0:
        raise ValueError(f"OU sigma must be >= 0, got {sigma}")
    _check_positive("OU tau", tau)
    noise = rng.standard_normal(n)
    if n == 0 or sigma == 0:
        return np.zeros(n)
    a = np.exp(-dt / tau)
    s = sigma * np.sqrt(1 - a * a)
    x = np.empty(n)
    x[0] = sigma * noise[0]
    for i in range(1, n):
        x[i] = a * x[i - 1] + s * noise[i]
    return x


def tracked(x: np.ndarray, t: np.ndarray, period_s: float | None) -> np.ndarray:
    """Model periodic active compensation: subtract the value at the last reset time.

    With tracking every `period_s`, the residual misalignment restarts from zero at
    each reset and wanders until the next one (sawtooth-like error).
    """
    if period_s is None:
        return x
    _check_positive("tracking period", period_s)
    epoch = np.floor(t / period_s).astype(int)
    first = np.r_[0, np.flatnonzero(np.diff(epoch)) + 1]
    base = np.empty_like(x)
    for i, start in enumerate(first):
        end = first[i + 1] if i + 1 < len(first) else len(x)
        base[start:end] = x[start]
    return x - base


def diurnal(t: np.ndarray, amplitude: float, phase_s: float = 0.0) -> np.ndarray:
    return amplitude * np.sin(2 * np.pi * (t + phase_s) / DAY_S)


def schedule_mask(cfg: ScheduleConfig, t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Boolean on/off state of an attack at macro times `t`."""
    mode = cfg.mode
    if mode == "always":
        return np.ones(len(t), bool)
    if mode == "never":
        return np.zeros(len(t), bool)
    if mode == "after":
        return t >= cfg.start_s
    if mode == "periodic":
        _check_positive("schedule period_s", cfg.period_s)
        if not 0 <= cfg.duty <= 1:
            raise ValueError("duty must be in [0, 1]")
        return ((t + cfg.phase_s) % cfg.period_s) < cfg.duty * cfg.period_s
    if mode == "random":
        # exact two-state continuous-time Markov chain sampled at the window times
        _check_positive("schedule mean_on_s", cfg.mean_on_s)
        _check_positive("schedule mean_off_s", cfg.mean_off_s)
        a, b = 1 / cfg.mean_on_s, 1 / cfg.mean_off_s          # on->off, off->on rates
        pi_on = b / (a + b)
        out = np.empty(len(t), bool)
        state = rng.random() < pi_on
        u = rng.random(len(t))
        for i in range(len(t)):
            out[i] = state
            if i + 1 < len(t):
                mix = 1 - np.exp(-(a + b) * (t[i + 1] - t[i]))
                p_switch = (1 - pi_on) * mix if state else pi_on * mix
                state = (not state) if u[i] < p_switch else state
        return out
    raise ValueError(f"unknown schedule mode {mode!r}")
