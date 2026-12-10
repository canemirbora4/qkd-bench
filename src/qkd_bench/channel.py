"""Quantum channel with pluggable effects.

SeQUeNCe's QuantumChannel applies loss and an optional i.i.d. polarization error
drawn from an unseeded generator. BenchChannel replaces that with a seeded
pipeline:

    pre-loss effects  ->  fiber loss  ->  post-loss effects  ->  Bob

Eve sits at Alice's output (pre-loss), so she sees every photon. Fiber drift
acts on whatever survives the fiber (post-loss). Effects are plain objects with
an `apply(photon, t_ps, window)` method; a pre-loss effect can remove a photon
by setting `photon.lost = True`.

Differences from SeQUeNCe's transmit, none of which BB84 needs: no send_bins
scheduling, no parallel (multi-timeline) hand-off, no null photons.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from sequence.components.optical_channel import QuantumChannel
from sequence.kernel.event import Event
from sequence.kernel.process import Process

if TYPE_CHECKING:
    from .timing import WindowClock


class ChannelEffect:
    """Base class for anything that acts on photons travelling Alice -> Bob."""

    stage = "post_loss"     # or "pre_loss"

    def apply(self, photon, t_ps: int, window: int) -> None:
        raise NotImplementedError

    def window_labels(self, k: int) -> dict:
        """Ground-truth values for window k (stored with the dataset)."""
        return {}


class BenchChannel(QuantumChannel):
    def __init__(self, name, timeline, attenuation_db_per_m: float, distance_m: float,
                 frequency: float, clock: "WindowClock", rng: np.random.Generator):
        super().__init__(name, timeline, attenuation=attenuation_db_per_m, distance=distance_m,
                         polarization_fidelity=1.0, frequency=frequency)
        self.clock = clock
        self.rng = rng
        self.pre_effects: list[ChannelEffect] = []
        self.post_effects: list[ChannelEffect] = []
        self.n_in = 0
        self.n_out = 0

    def add_effect(self, effect: ChannelEffect) -> None:
        if effect.stage == "pre_loss":
            self.pre_effects.append(effect)
        elif effect.stage == "post_loss":
            self.post_effects.append(effect)
        else:
            raise ValueError(f"unknown effect stage {effect.stage!r}")

    def effects(self) -> list[ChannelEffect]:
        return self.pre_effects + self.post_effects

    def transmit(self, qubit, source) -> None:
        self.transmit_at(qubit, source, self.timeline.now())

    # Adapted from SeQUeNCe QuantumChannel.transmit (sequence/components/optical_channel.py).
    def transmit_at(self, qubit, source, now: int) -> None:
        """Send a photon that leaves Alice at time `now` (>= timeline.now())."""
        assert self.delay >= 0, f"channel {self.name} not initialised"
        assert source == self.sender
        if qubit.encoding_type["name"] != "polarization" or qubit.use_qm:
            raise NotImplementedError("BenchChannel supports free polarization photons only")

        if now < self.timeline.now():
            raise ValueError("cannot transmit a photon in the past")
        k = self.clock.window_of(now)
        self.n_in += 1
        for effect in self.pre_effects:
            effect.apply(qubit, now, k)
        # Draw for every photon so effects that remove photons do not shift this stream.
        lost_in_fiber = self.rng.random() < self.loss
        if lost_in_fiber or getattr(qubit, "lost", False):
            return
        for effect in self.post_effects:
            effect.apply(qubit, now, k)
        self.n_out += 1
        process = Process(self.receiver, "receive_qubit", [source.name, qubit])
        self.timeline.schedule(Event(now + self.delay, process))
