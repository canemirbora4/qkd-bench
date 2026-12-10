"""BB84 node and protocol for the bench.

Changes from SeQUeNCe 1.3.1, all needed for long, logged runs:

1. Timing fix. SeQUeNCe's Bob sets `start_time = now` in end_photon_pulse, and
   `now` is one picosecond before the batch ends. Bob's slot grid therefore
   slides 1 ps per batch; after a few hundred batches his bits land in the
   wrong slots and a noiseless link shows ~50% QBER. Here both sides take batch
   start times from the WindowClock: batch j starts at clock.batch_start(j) at
   Alice and qdelay later at Bob.
2. Batches follow the window schedule: `batches_per_window` back-to-back
   batches, then an idle gap (see timing.py), then the next window.
3. Basis list length uses round() instead of int() to avoid an off-by-one.
4. Logging hooks: Alice keeps a queue of what she sent (time, intensity class,
   basis, bit); Bob's node keeps per-slot click flags for both detectors (so
   double clicks are not lost) and an inter-click interval histogram. When Bob
   compares bases, the matching batch from both sides goes to the PulseLogger.
5. Message dispatch uses isinstance (SeQUeNCe's `type(p) == ...` rejects subclasses).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from sequence.kernel.event import Event
from sequence.kernel.process import Process
from sequence.qkd.BB84 import BB84, BB84Message, BB84MsgType
from sequence.topology.node import Node, QKDNode
from sequence.utils.encoding import polarization

from .hardware import BenchQSDetector, DecoyLightSource

if TYPE_CHECKING:
    from .logger import PulseLogger
    from .timing import WindowClock

# inter-click interval histogram edges, in pulse slots: 1, 2, 3-4, 5-8, ..., >=513
ICI_EDGES = np.array([1, 2, 3, 5, 9, 17, 33, 65, 129, 257, 513, np.iinfo(np.int64).max])
N_ICI_BINS = len(ICI_EDGES) - 1


class BenchBB84(BB84):
    def __init__(self, owner, name, lightsource, qsdetector, clock: "WindowClock",
                 logger: "PulseLogger"):
        super().__init__(owner, name, lightsource, qsdetector)
        self.clock = clock
        self.logger = logger
        self.sent_queue: list[tuple] = []     # Alice: (t, classes, bases, bits) per batch
        self.batch_index = 0                  # next batch to send (Alice) / receive (Bob)
        self.n_logged_batches = 0
        self._started = False

    @property
    def total_batches(self) -> int:
        return self.clock.n_windows * self.clock.batches_per_window

    # ---------------------------------------------------------------- Alice
    # Adapted from SeQUeNCe BB84.start_protocol (sequence/qkd/BB84.py).
    def start_protocol(self) -> None:
        if len(self.key_lengths) == 0:
            self.ready = True
            return
        if self._started:
            raise RuntimeError("BenchBB84 supports a single key request per run")
        self.basis_lists, self.another.basis_lists = [], []
        self.bit_lists, self.another.bit_lists = [], []
        self.key_bits, self.another.key_bits = [], []
        self.latency = self.another.latency = 0
        self.sent_queue = []
        self.batch_index = self.another.batch_index = 0
        self.another.owner.reset_click_state()
        self.working = self.another.working = True

        ls = self.owner.components[self.ls_name]
        self.ls_freq = ls.frequency
        self.light_time = self.clock.pulses_per_batch / self.ls_freq

        self.start_time = int(self.owner.timeline.now()) + round(
            self.owner.cchannels[self.another.owner.name].delay)
        if self.clock.t0 is None:
            self.clock.t0 = self.start_time
        elif self.clock.t0 != self.start_time:
            raise RuntimeError(f"clock.t0={self.clock.t0} but first batch starts at {self.start_time}")
        self._started = True
        message = BB84Message(BB84MsgType.BEGIN_PHOTON_PULSE, self.another.name,
                              frequency=self.ls_freq, light_time=self.light_time,
                              start_time=self.start_time, wavelength=ls.wavelength)
        self.owner.send_message(self.another.owner.name, message)
        self.owner.timeline.schedule(Event(self.start_time, Process(self, "begin_photon_pulse", [])))
        self.last_key_time = self.owner.timeline.now()

    # Adapted from SeQUeNCe BB84.begin_photon_pulse, including its shutdown branch (sequence/qkd/BB84.py).
    def begin_photon_pulse(self) -> None:
        now = self.owner.timeline.now()
        if self.working and self.batch_index < self.total_batches and now < self.end_run_times[0]:
            assert now == self.clock.batch_start(self.batch_index)
            self.owner.destination = self.another.owner.name
            num_pulses = int(round(self.light_time * self.ls_freq))
            basis_list = np.random.choice([0, 1], num_pulses)
            bit_list = np.random.choice([0, 1], num_pulses)
            ls = self.owner.components[self.ls_name]
            bases = ls.encoding_type["bases"]
            ls.emit([bases[b][x] for b, x in zip(basis_list, bit_list)])
            self.basis_lists.append(basis_list)
            self.bit_lists.append(bit_list)
            self.sent_queue.append((now, ls.last_classes, basis_list, bit_list))
            self.start_time = now
            self.batch_index += 1
            nxt = self.clock.batch_start(self.batch_index)
            self.owner.timeline.schedule(Event(nxt, Process(self, "begin_photon_pulse", [])))
        else:
            # same shutdown as SeQUeNCe's BB84
            self.working = self.another.working = False
            for lst in (self.key_lengths, self.keys_left_list, self.end_run_times,
                        self.another.key_lengths, self.another.end_run_times):
                if lst:
                    lst.pop(0)
            t = now + self.owner.qchannels[self.another.owner.name].delay + 1
            self.owner.timeline.schedule(Event(t, Process(self, "start_protocol", [])))

    # ------------------------------------------------------------------ Bob
    # Adapted from SeQUeNCe BB84.set_measure_basis_list (sequence/qkd/BB84.py).
    def set_measure_basis_list(self) -> None:
        num_pulses = int(round(self.light_time * self.ls_freq))
        basis_list = np.random.choice([0, 1], num_pulses)
        self.basis_lists.append(basis_list)
        self.owner.components[self.qsd_name].set_basis_list(basis_list, self.start_time, self.ls_freq)

    # Adapted from SeQUeNCe the guard in BB84.received_message (sequence/qkd/BB84.py).
    def _active(self) -> bool:
        return (self.working and len(self.end_run_times) > 0
                and self.owner.timeline.now() < self.end_run_times[0])

    def _qdelay(self) -> int:
        return self.owner.qchannels[self.another.owner.name].delay

    # Adapted from SeQUeNCe BB84.end_photon_pulse (sequence/qkd/BB84.py).
    def end_photon_pulse(self) -> None:
        if not self._active():
            return
        bits = self.owner.get_bits(self.light_time, self.start_time, self.ls_freq, self.qsd_name,
                                   batch_index=self.batch_index)
        self.bit_lists.append(bits)
        self.batch_index += 1
        if self.batch_index < self.total_batches:
            self.start_time = self.clock.batch_start(self.batch_index) + self._qdelay()
            self.set_measure_basis_list()
            self.owner.timeline.schedule(
                Event(self.start_time + self.clock.batch_ps - 1, Process(self, "end_photon_pulse", [])))
        self.owner.send_message(self.another.owner.name,
                                BB84Message(BB84MsgType.RECEIVED_QUBITS, self.another.name))

    def received_message(self, src: str, msg) -> None:
        if self.role == 1 and msg.msg_type is BB84MsgType.BASIS_LIST and self._active():
            self._log_batch(msg)
        super().received_message(src, msg)

    def _log_batch(self, msg) -> None:
        alice = self.another
        t, classes, a_bases, a_bits = alice.sent_queue.pop(0)
        c0, c1, ici, bob_start, j = self.owner.click_queue.pop(0)
        # Alice side: what Bob is told matches what Alice logged
        if not np.array_equal(np.asarray(msg.bases), np.asarray(a_bases)):
            raise RuntimeError("batch alignment lost on Alice's side")
        # Bob side: his batch is the one Alice sent, on the same slot grid
        if bob_start != t + self._qdelay() or len(self.basis_lists[0]) != len(a_bases):
            raise RuntimeError(f"batch alignment lost on Bob's side (batch {j})")
        self.logger.add_batch(t, classes, np.asarray(a_bases), np.asarray(a_bits),
                              np.asarray(self.basis_lists[0]), c0, c1, ici,
                              t_log=self.owner.timeline.now())
        self.n_logged_batches += 1


class BenchQKDNode(QKDNode):
    """QKDNode with a decoy source, afterpulsing receiver and BenchBB84."""

    # Adapted from SeQUeNCe QKDNode.__init__ (sequence/topology/node.py).
    def __init__(self, name, timeline, clock, logger, mus, probs, detector_kwargs,
                 source_rng: np.random.Generator, seed=None):
        Node.__init__(self, name, timeline, seed)
        self.encoding = polarization
        self.destination = None
        self.clock = clock
        self.reset_click_state()

        ls = DecoyLightSource(name + ".lightsource", timeline, clock.frequency, mus, probs, source_rng)
        self.add_component(ls)
        ls.add_receiver(self)
        qsd = BenchQSDetector(name + ".qsdetector", timeline, **detector_kwargs)
        self.add_component(qsd)
        self.set_first_component(qsd.name)

        self.protocol_stack = [None] * 5
        bb84 = BenchBB84(self, name + ".BB84", ls.name, qsd.name, clock, logger)
        self.protocol_stack[0] = bb84
        self.protocols.append(bb84)

    @property
    def qsdetector(self) -> BenchQSDetector:
        return self.components[self.name + ".qsdetector"]

    def reset_click_state(self) -> None:
        self.click_queue: list[tuple] = []
        self._pending = [[], []]        # detection times past the end of the previous batch
        self._last_click = None         # (window, global slot) of the previous click

    # Adapted from SeQUeNCe QKDNode.receive_message (sequence/topology/node.py).
    def receive_message(self, src: str, msg) -> None:
        # SeQUeNCe matches `type(protocol) == msg.protocol_type`, which rejects subclasses
        for protocol in self.protocols:
            if isinstance(protocol, msg.protocol_type):
                protocol.received_message(src, msg)
                return
        raise RuntimeError(f"no protocol on {self.name} accepts {msg.protocol_type}")

    # Adapted from SeQUeNCe QKDNode.get_bits (sequence/topology/node.py).
    def get_bits(self, light_time, start_time, frequency, detector_name, batch_index=0):
        """SeQUeNCe's QKDNode.get_bits, plus click flags and an inter-click interval histogram.

        Differences from SeQUeNCe, both deliberate:
        - A slot with clicks in both detectors is a double click (-1) even when one
          detector clicked twice; SeQUeNCe can return a bit in that rare case.
        - Clicks in the last half slot before get_bits runs (they round to the next
          batch's first slot) are carried over instead of being lost.
        Interval histogram: gaps between consecutive clicked slots (both detectors
        together, a double click counts once), continued across batches of the same
        window and restarted at each window.
        """
        qsd = self.components[detector_name]
        times = qsd.get_photon_times()
        n = int(round(light_time * frequency))
        clicks = np.zeros((2, n), dtype=bool)
        pending = [[], []]
        for d in (0, 1):
            ts = self._pending[d] + list(times[d])
            if not ts:
                continue
            arr = np.asarray(ts, dtype=np.int64)
            idx = np.rint((arr - int(start_time)) * frequency * 1e-12).astype(np.int64)
            clicks[d, idx[(idx >= 0) & (idx < n)]] = True
            pending[d] = arr[idx >= n].tolist()
        self._pending = pending
        c0, c1 = clicks
        bits = np.full(n, -1, dtype=np.int8)
        bits[c0 & ~c1] = 0
        bits[c1 & ~c0] = 1

        window = batch_index // self.clock.batches_per_window
        slots = np.flatnonzero(c0 | c1) + (batch_index % self.clock.batches_per_window) * n
        if self._last_click is not None and self._last_click[0] == window:
            slots = np.r_[self._last_click[1], slots]
        if len(slots):
            self._last_click = (window, int(slots[-1]))
        ici = np.histogram(np.diff(slots), bins=ICI_EDGES)[0] if len(slots) > 1 \
            else np.zeros(N_ICI_BINS, dtype=np.int64)
        self.click_queue.append((c0, c1, ici, int(start_time), batch_index))
        return bits
