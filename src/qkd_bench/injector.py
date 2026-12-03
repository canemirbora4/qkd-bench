"""Injection of unpolarized noise photons at Bob's receiver.

Used by Raman noise (benign) and the partial jammer (attack). Photons arrive
at Bob's pulse slots (gated detection), pass Bob's beam splitter in the basis he
chose for that slot, and are then subject to detector efficiency, dead time and
afterpulsing like signal photons. Each photon has a random linear polarization
(density matrix I/2 for any single measurement), so it gives a random bit in
either basis.

The photon rate is constant inside a window and may change between windows.
At the start of each window (at Bob) the injector draws N ~ Poisson(rate *
duration) photons at uniformly chosen slots, which is an independent Poisson
count per slot. All randomness, including the measurement of the noise photons,
comes from the injector's own generator, and photons that share a slot are
delivered together in a fixed order, so enabling an injector never changes the
random draws used for signal photons.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from sequence.kernel.entity import Entity
from sequence.kernel.event import Event
from sequence.kernel.process import Process

from .hardware import fast_photon

if TYPE_CHECKING:
    from .timing import WindowClock


class NoisePhotonInjector(Entity):
    label_prefix = "noise"

    def __init__(self, name, timeline, bob, clock: "WindowClock", rng: np.random.Generator,
                 qchannel_delay_ps: int):
        super().__init__(name, timeline)
        self.bob = bob
        self.clock = clock
        self.rng = rng
        self.qdelay = qchannel_delay_ps
        self.rates = np.zeros(clock.n_windows)       # photons/s actually used per window
        self.injected = np.zeros(clock.n_windows, dtype=np.int64)

    # subclasses override
    def rate_for_window(self, k: int) -> float:
        raise NotImplementedError

    def window_labels(self, k: int) -> dict:
        return {f"{self.label_prefix}_rate": float(self.rates[k]),
                f"{self.label_prefix}_injected": int(self.injected[k])}

    def init(self) -> None:
        if self.clock.t0 is None:
            raise RuntimeError("clock.t0 must be set before the timeline is initialised")
        self.rates[:] = 0
        self.injected[:] = 0
        self._schedule_wake(0)

    def _window_start_at_bob(self, k: int) -> int:
        return self.clock.window_start(k) + self.qdelay

    def _schedule_wake(self, k: int) -> None:
        if k < self.clock.n_windows:
            self.timeline.schedule(Event(self._window_start_at_bob(k), Process(self, "start_window", [k])))

    def start_window(self, k: int) -> None:
        rate = float(self.rate_for_window(k))
        if not np.isfinite(rate) or rate < 0:
            raise ValueError(f"{self.name}: invalid photon rate {rate} in window {k}")
        self.rates[k] = rate
        n = int(self.rng.poisson(rate * self.clock.window_ps * 1e-12)) if rate > 0 else 0
        if n:
            slots = np.sort(self.rng.integers(0, self.clock.pulses_per_window, size=n))
            angles = self.rng.uniform(0, np.pi, size=n)
            start = self._window_start_at_bob(k)
            uniq, first = np.unique(slots, return_index=True)
            bounds = np.r_[first, n]
            for i, slot in enumerate(uniq):
                group = [fast_photon(self.timeline, (complex(np.cos(a)), complex(np.sin(a))), "noise",
                                     location=self) for a in angles[bounds[i]:bounds[i + 1]]]
                b, w = divmod(int(slot), self.clock.pulses_per_batch)
                t = start + b * self.clock.batch_ps + w * self.clock.period_ps
                self.timeline.schedule(Event(t, Process(self, "deliver", [group])))
            self.injected[k] = n
        self._schedule_wake(k + 1)

    def deliver(self, photons) -> None:
        qsd = self.bob.qsdetector
        for photon in photons:
            qsd.receive_noise(photon, self.rng)


def expected_signal_click_prob(cfg, extra_noise_rate: float = 0.0) -> float:
    """Expected probability that a pulse slot gives a click at Bob, before any jamming.

    Signal of all intensity classes, dark counts of both detectors, and an extra
    in-gate noise photon rate (e.g. Raman, photons/s). Dead time thins signal and
    noise clicks alike, so it cancels in the jammer calibration and is ignored.
    """
    mus, probs = cfg.source.intensities()
    eta_d = cfg.detector.efficiency
    eta = cfg.link.transmittance() * eta_d
    p_sig = sum(p * (1 - np.exp(-mu * eta)) for mu, p in zip(mus, probs))
    p_dark = 2 * cfg.detector.dark_count_rate / cfg.source.frequency
    p_noise = 1 - np.exp(-extra_noise_rate / cfg.source.frequency * eta_d)
    return float(p_sig + p_dark + p_noise)
