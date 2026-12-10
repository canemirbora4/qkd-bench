"""Hardware models built on SeQUeNCe components.

DecoyLightSource      every pulse gets a random intensity class (signal / decoy / vacuum)
AfterpulsingDetector  SeQUeNCe's detector + afterpulsing, exact dead time, own random streams
BenchQSDetector       polarization receiver (beam splitter + 2 detectors) using the above

Random streams. Every source of randomness has its own seeded generator, so
switching one module on or off does not shift the random numbers another module
draws (common random numbers across paired runs):
  source      intensity class and photon number           (DecoyLightSource.rng)
  dark        dark-count arrival times, per detector       (AfterpulsingDetector.dark_rng)
  afterpulse  afterpulse decisions and delays, per detector (AfterpulsingDetector.ap_rng)
  Bob's node  beam-splitter outcome and efficiency for signal photons only
  injectors   the same for noise photons, via BenchQSDetector.receive_noise
"""

from __future__ import annotations

import numpy as np
from sequence.components.beam_splitter import BeamSplitter
from sequence.components.detector import Detector, QSDetector, QSDetectorPolarization
from sequence.components.light_source import LightSource
from sequence.components.photon import Photon
from sequence.kernel.event import Event
from sequence.kernel.process import Process
from sequence.kernel.quantum_state.free import FreeQuantumState
from sequence.utils.encoding import polarization


# Adapted from SeQUeNCe Photon.__init__ (sequence/components/photon.py).
def fast_photon(timeline, state: tuple, name: str = "", wavelength: float = 1550, location=None) -> Photon:
    """Create a free polarization photon without Photon.__init__'s per-photon checks.

    Profiling showed Photon.__init__ taking ~40% of run time (assertions and a
    log2 per photon). The states we pass are basis states or normalized
    (cos, sin) pairs, so the checks are redundant. The result has exactly the
    attributes Photon.__init__ sets for use_qm=False.
    """
    qs = FreeQuantumState.__new__(FreeQuantumState)
    qs.state = state
    qs.keys = []
    qs.entangled_states = [qs]
    ph = Photon.__new__(Photon)
    ph.name = name
    ph.timeline = timeline
    ph.wavelength = wavelength
    ph.location = location
    ph.encoding_type = polarization
    ph.is_null = False
    ph.loss = 0
    ph.use_qm = False
    ph.quantum_state = qs
    return ph


class DecoyLightSource(LightSource):
    """Weak laser with decoy states.

    SeQUeNCe's LightSource uses a single mean photon number. Here each pulse
    draws an intensity class with probabilities `probs`, then a Poisson photon
    number with that class's mean. The classes of the last emitted batch are kept
    in `last_classes` so the logger can attach them to the pulse records.

    Photons are handed straight to the BenchChannel with their emission time
    (no event per photon). `mean_photon_num` is kept equal to the signal
    intensity because SeQUeNCe's BB84 reads it; BenchBB84 sets the batch length.
    SeQUeNCe's `phase_error` and `linewidth` are not supported (phase_error
    crashes for polarization encoding in sequence 1.3.1; linewidth defaults to 0).
    """

    def __init__(self, name, timeline, frequency: float, mus, probs, rng: np.random.Generator,
                 wavelength: float = 1550):
        super().__init__(name, timeline, frequency=frequency, wavelength=wavelength,
                         mean_photon_num=float(mus[0]), encoding_type=polarization)
        self.mus = np.asarray(mus, dtype=float)
        self.probs = np.asarray(probs, dtype=float)
        if len(self.mus) != len(self.probs) or abs(self.probs.sum() - 1) > 1e-9:
            raise ValueError("intensity probabilities must match intensities and sum to 1")
        self.rng = rng
        self.last_classes: np.ndarray | None = None

    # Adapted from SeQUeNCe LightSource.emit (sequence/components/light_source.py).
    def emit(self, state_list) -> None:
        n = len(state_list)
        if len(self.mus) == 1:
            classes = np.zeros(n, dtype=np.int8)
        else:
            classes = self.rng.choice(len(self.mus), size=n, p=self.probs).astype(np.int8)
        counts = self.rng.poisson(self.mus[classes])
        self.last_classes = classes

        start = self.timeline.now()
        period = int(round(1e12 / self.frequency))
        node = self.owner
        dest = getattr(node, "destination", None)
        channel = node.qchannels.get(dest) if dest is not None else None
        direct = channel is not None and hasattr(channel, "transmit_at")
        for i in np.flatnonzero(counts):
            state = state_list[i]
            t = start + int(i) * period
            for _ in range(int(counts[i])):
                photon = fast_photon(self.timeline, state, str(i), self.wavelength, node)
                if direct:
                    channel.transmit_at(photon, node, t)
                else:
                    self.timeline.schedule(Event(t, Process(self._receivers[0], "get", [photon])))
                self.photon_counter += 1


class AfterpulsingDetector(Detector):
    """Single-photon detector: efficiency, dark counts, exact dead time, afterpulsing.

    Dead time: `dead_ps` integer picoseconds, non-paralyzable (SeQUeNCe derives it
    from a count rate with a ceil, which is off by 1 ps for some values).

    Afterpulsing: after every recorded click (real photon, dark count, or
    afterpulse) the detector fires again with probability `afterpulse_prob`, in the
    same detector, after the dead time plus an exponential delay with mean
    `afterpulse_tau_ps` (single trap level; by memorylessness this is trap release
    conditioned on surviving the hold-off). An afterpulse that falls in dead time
    caused by another click is lost, so the realized afterpulse share is below p at
    high count rates; `n_afterpulses` counts only realized ones.
    """

    def __init__(self, name, timeline, efficiency=0.9, dark_count=0.0, dead_ps=10_000,
                 time_resolution=150, afterpulse_prob=0.0, afterpulse_tau_ps=50_000):
        dead_ps = max(1, int(round(dead_ps)))
        super().__init__(name, timeline, efficiency=efficiency, dark_count=dark_count,
                         count_rate=1e12 / dead_ps, time_resolution=int(time_resolution))
        self.dead_ps = dead_ps
        self.afterpulse_prob = afterpulse_prob
        self.afterpulse_tau_ps = afterpulse_tau_ps
        self.dark_rng: np.random.Generator | None = None
        self.ap_rng: np.random.Generator | None = None
        self.n_clicks = 0
        self.n_afterpulses = 0
        self.n_afterpulses_lost = 0

    def set_streams(self, dark_rng: np.random.Generator, ap_rng: np.random.Generator) -> None:
        self.dark_rng = dark_rng
        self.ap_rng = ap_rng

    def init(self):
        if self.dark_rng is None or self.ap_rng is None:
            raise RuntimeError(f"{self.name}: call set_streams() before the timeline starts")
        self.n_clicks = self.n_afterpulses = self.n_afterpulses_lost = 0
        super().init()

    # Adapted from SeQUeNCe Detector.add_dark_count (sequence/components/detector.py).
    def add_dark_count(self) -> None:
        """SeQUeNCe's Poisson dark counts, drawn from this detector's own stream."""
        dt = int(self.dark_rng.exponential(1 / self.dark_count) * 1e12)
        t = self.timeline.now() + dt
        self.timeline.schedule(Event(t, Process(self, "add_dark_count", [])))
        self.timeline.schedule(Event(t, Process(self, "record_detection", [])))

    # Adapted from SeQUeNCe Detector.record_detection (sequence/components/detector.py).
    def record_detection(self) -> bool:
        """Record a click unless the detector is dead. Returns True if recorded."""
        now = self.timeline.now()
        if now <= self.next_detection_time:
            return False
        res = self.time_resolution
        q, r = divmod(now, res)                      # round to the resolution grid, half to even
        if 2 * r > res or (2 * r == res and q % 2 == 1):
            q += 1
        self.notify({"time": q * res})
        self.next_detection_time = now + self.dead_ps
        self.n_clicks += 1
        if self.afterpulse_prob > 0 and self.ap_rng.random() < self.afterpulse_prob:
            delay = self.dead_ps + 1 + int(self.ap_rng.exponential(self.afterpulse_tau_ps))
            self.timeline.schedule(Event(now + delay, Process(self, "_afterpulse", [])))
        return True

    def _afterpulse(self) -> None:
        if self.record_detection():
            self.n_afterpulses += 1
        else:
            self.n_afterpulses_lost += 1


class BenchQSDetector(QSDetectorPolarization):
    """Polarization receiver identical to SeQUeNCe's, but with AfterpulsingDetector.

    The body of QSDetectorPolarization.__init__ is repeated here because calling it
    would register detectors under the same timeline names twice.
    """

    # Adapted from SeQUeNCe QSDetectorPolarization.__init__ (sequence/components/detector.py).
    def __init__(self, name, timeline, **detector_kwargs):
        QSDetector.__init__(self, name, timeline)
        for i in range(2):
            d = AfterpulsingDetector(f"{name}.detector{i}", timeline, **detector_kwargs)
            self.detectors.append(d)
            d.attach(self)
        self.splitter = BeamSplitter(name + ".splitter", timeline)
        self.splitter.add_receiver(self.detectors[0])
        self.splitter.add_receiver(self.detectors[1])
        self.trigger_times = [[], []]
        self.components = [self.splitter] + self.detectors

    # Adapted from SeQUeNCe BeamSplitter.get and Detector.get (sequence/components/beam_splitter.py, detector.py).
    def receive_noise(self, photon, rng: np.random.Generator) -> None:
        """Measure a noise photon exactly like BeamSplitter.get + Detector.get, but with `rng`.

        Noise photons (Raman, jammer) then never consume Bob's node generator, so
        enabling them does not change the random draws used for signal photons.
        """
        sp = self.splitter
        index = int((self.timeline.now() - sp.start_time) * sp.frequency * 1e-12)
        if not 0 <= index < len(sp.basis_list):
            return
        res = Photon.measure(polarization["bases"][sp.basis_list[index]], photon, rng)
        det = self.detectors[res]
        det.photon_counter += 1
        if rng.random() < det.efficiency:
            det.record_detection()


def detector_kwargs(cfg, dark: bool = True) -> dict:
    """Translate a DetectorConfig into AfterpulsingDetector arguments.

    dark=False gives a detector without dark counts or afterpulses (Alice's unused receiver).
    """
    return dict(efficiency=cfg.efficiency,
                dark_count=cfg.dark_count_rate if dark else 0.0,
                dead_ps=cfg.dead_time_ns * 1e3, time_resolution=cfg.time_resolution_ps,
                afterpulse_prob=cfg.afterpulse_prob if dark else 0.0,
                afterpulse_tau_ps=cfg.afterpulse_tau_ns * 1e3)
