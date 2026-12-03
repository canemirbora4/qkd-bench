"""Build a link from a ScenarioConfig and run it.

    cfg -> Link(cfg) -> run() -> ScenarioResult

Seeding. One integer seed per scenario. Every source of randomness gets its own
stream, derived from (seed, stream name), so adding a stream never changes the
others, and switching a module on or off does not change the draws of any
other module. Bob's per-photon streams are also reseeded per window, so an
attack changes only the windows it is active in (common random numbers between
paired runs; tested in test_repro.py). SeQUeNCe's BB84
draws bases and bits from the global numpy generator, which is seeded from its
own stream; run scenarios in separate processes.
"""

from __future__ import annotations

import time
import zlib
from dataclasses import dataclass, field

import numpy as np
from sequence.components.optical_channel import ClassicalChannel, QuantumChannel
from sequence.kernel.entity import Entity
from sequence.kernel.event import Event
from sequence.kernel.process import Process
from sequence.kernel.timeline import Timeline
from sequence.qkd.BB84 import pair_bb84_protocols

from .attacks import Adversary, FaradayAttack, InterceptResend, LossAttack, PartialJammer
from .channel import BenchChannel
from .config import ScenarioConfig
from .features import rolling_decoy_features, window_features
from .hardware import detector_kwargs
from .injector import expected_signal_click_prob
from .logger import PulseLogger
from .noise import PolarizationDrift, RamanSource
from .protocol import BenchQKDNode
from .timing import WindowClock, schedule_mask

# Label columns present in every row, with the value they take when a module is off.
LABEL_DEFAULTS = {
    "drift_theta": 0.0, "drift_phi": 0.0, "drift_chi": 0.0, "drift_err_z": 0.0, "drift_err_x": 0.0,
    "raman_power_mw": 0.0, "raman_rate": 0.0, "raman_injected": 0,
    "ir_scheduled": False, "ir_active": False, "ir_fraction": 0.0, "ir_attacked_share": 0.0,
    "ir_info_window": -1,
    "jam_scheduled": False, "jam_active": False, "jam_target_increase": 0.0, "jam_rate": 0.0,
    "jam_injected": 0, "jam_info_window": -1,
    "loss_active": False, "loss_extra_db": 0.0,
    "faraday_active": False, "faraday_rotation": 0.0,
}
ATTACK_FLAGS = (("ir_active", "intercept_resend"), ("jam_active", "jamming"),
                ("loss_active", "loss"), ("faraday_active", "faraday"))


def stream(seed: int, name: str) -> np.random.SeedSequence:
    """Independent seed sequence for one named random stream of a scenario."""
    return np.random.SeedSequence(int(seed), spawn_key=(zlib.crc32(name.encode()),))


def rng(seed: int, name: str) -> np.random.Generator:
    return np.random.default_rng(stream(seed, name))


class WindowReseeder(Entity):
    """Gives Bob's per-photon random streams a fresh seed at the start of every window.

    Bob's beam-splitter/efficiency draws and his afterpulse draws are consumed per
    arriving photon or per click. An attack that changes how many photons arrive
    or how many clicks happen would otherwise shift these streams for all later
    windows. Reseeding at each window (during the idle gap, before the first
    photon arrives) confines every change to the windows where it happens.
    """

    def __init__(self, name, timeline, link: "Link"):
        super().__init__(name, timeline)
        self.link = link

    def init(self) -> None:
        for k in range(self.link.clock.n_windows):
            t = self.link.clock.window_start(k) + self.link.qdelay - 1
            self.timeline.schedule(Event(t, Process(self, "reseed", [k])))

    def reseed(self, k: int) -> None:
        s, bob = self.link.cfg.seed, self.link.bob
        bob.generator = rng(s, f"bob_node/w{k}")
        for i, det in enumerate(bob.qsdetector.detectors):
            det.ap_rng = rng(s, f"bob_afterpulse{i}/w{k}")


@dataclass
class ScenarioResult:
    config: ScenarioConfig
    rows: list[dict]                  # one dict per window: features + labels
    counts: np.ndarray                # [window, class, a_basis, b_basis, a_bit, outcome]
    ici: np.ndarray                   # [window, bin]
    meta: dict = field(default_factory=dict)


class Link:
    def __init__(self, cfg: ScenarioConfig):
        self.cfg = cfg
        s = int(cfg.seed)
        np.random.seed(stream(s, "global").generate_state(4))

        self.clock = clock = WindowClock(cfg.source.frequency, cfg.window)
        mus, probs = cfg.source.intensities()
        self.mus = mus

        self.tl = tl = Timeline(10 ** 18)       # real stop time is set in run()
        self.logger = PulseLogger(clock, n_classes=len(mus))
        self.alice = BenchQKDNode("alice", tl, clock, self.logger, mus, probs,
                                  detector_kwargs(cfg.detector, dark=False), rng(s, "source"),
                                  seed=stream(s, "alice_node"))
        self.bob = BenchQKDNode("bob", tl, clock, self.logger, mus, probs,
                                detector_kwargs(cfg.detector), rng(s, "unused_bob_source"),
                                seed=stream(s, "bob_node"))
        for node in (self.alice, self.bob):
            for i, det in enumerate(node.qsdetector.detectors):
                det.set_streams(rng(s, f"{node.name}_dark{i}"), rng(s, f"{node.name}_afterpulse{i}"))
        pair_bb84_protocols(self.alice.protocol_stack[0], self.bob.protocol_stack[0])

        dist_m = cfg.link.distance_km * 1e3
        cdelay = cfg.link.classical_delay_ps or 0       # 0 -> SeQUeNCe uses the distance
        for src, dst in ((self.alice, self.bob), (self.bob, self.alice)):
            ClassicalChannel(f"cc_{src.name}_{dst.name}", tl, distance=dist_m, delay=cdelay).set_ends(src, dst.name)
        att = cfg.link.attenuation_db_per_km / 1e3
        self.qchannel = BenchChannel("qc_alice_bob", tl, att, dist_m, cfg.source.frequency, clock,
                                     rng(s, "channel"))
        self.qchannel.set_ends(self.alice, self.bob.name)
        # reverse channel is never used for photons, but SeQUeNCe's BB84 reads its delay
        back = QuantumChannel("qc_bob_alice", tl, attenuation=att, distance=dist_m,
                              frequency=cfg.source.frequency)
        back.set_ends(self.bob, self.alice.name)
        self.cdelay = int(round(self.alice.cchannels["bob"].delay))
        self.qdelay = int(round(dist_m / back.light_speed))      # = both channels' delay after init

        # Window k-1's QBER is public at Alice's side before window k starts.
        gap = cfg.window.gap_ps
        if gap is None:
            gap = self.qdelay + 3 * self.cdelay + clock.batch_ps
        clock.set_gap(gap)
        clock.t0 = self.cdelay                  # the first pulse leaves when BEGIN reaches Bob
        self.logger.disclosure_delay_ps = self.cdelay
        macro_t = clock.macro_times()

        self.reseeder = WindowReseeder("reseeder", tl, self)
        self.adversary = Adversary(self.logger)
        self.effects, self.injectors = [], []
        if cfg.intercept_resend.enabled:
            c = cfg.intercept_resend
            self.ir = InterceptResend(c, schedule_mask(c.schedule, macro_t, rng(s, "ir_sched")),
                                      rng(s, "ir"), self.adversary)
            self.effects.append(self.ir)
        if cfg.loss_attack.enabled:
            c = cfg.loss_attack
            self.loss_attack = LossAttack(c, schedule_mask(c.schedule, macro_t, rng(s, "loss_sched")),
                                          rng(s, "loss"))
            self.effects.append(self.loss_attack)
        if cfg.faraday.enabled:
            c = cfg.faraday
            self.faraday = FaradayAttack(c, schedule_mask(c.schedule, macro_t, rng(s, "faraday_sched")),
                                         self.adversary)
            self.effects.append(self.faraday)
        if cfg.drift.enabled:
            self.drift = PolarizationDrift(cfg.drift, macro_t, stream(s, "drift"))
            self.effects.append(self.drift)
        for effect in self.effects:
            self.qchannel.add_effect(effect)

        raman_rate = 0.0
        if cfg.raman.enabled:
            self.raman = RamanSource("raman", tl, self.bob, clock, rng(s, "raman"), self.qdelay,
                                     cfg.raman, cfg.link, macro_t, stream(s, "raman_traj"))
            self.injectors.append(self.raman)
            raman_rate = self.raman.mean_rate()
        if cfg.jammer.enabled:
            c = cfg.jammer
            self.jammer = PartialJammer("jammer", tl, self.bob, clock, rng(s, "jam"), self.qdelay, c,
                                        schedule_mask(c.schedule, macro_t, rng(s, "jam_sched")),
                                        expected_signal_click_prob(cfg, raman_rate),
                                        cfg.detector.efficiency, self.adversary)
            self.injectors.append(self.jammer)

    def run(self) -> ScenarioResult:
        cfg, clock = self.cfg, self.clock
        end = clock.window_start(clock.n_windows)     # Alice stops here, after the last gap
        self.tl.stop_time = end + self.qdelay + 10

        t_start = time.time()
        self.tl.init()
        if self.bob.qchannels["alice"].delay != self.qdelay or self.qchannel.delay != self.qdelay:
            raise RuntimeError("quantum channel delays disagree")
        alice_bb84 = self.alice.protocol_stack[0]
        alice_bb84.push(cfg.bb84_keylen, 10 ** 12, run_time=end + 1)
        self.tl.run()
        wall = time.time() - t_start

        complete = self.logger.complete()
        if not complete.all():
            missing = np.flatnonzero(~complete).tolist()
            raise RuntimeError(f"scenario {cfg.name!r}: windows {missing} incomplete")

        rolling = rolling_decoy_features(self.logger.counts, self.mus) if len(self.mus) == 3 else None
        rows = []
        for k in range(clock.n_windows):
            row = {"scenario": cfg.name, "seed": cfg.seed, "window": k,
                   "macro_time_s": clock.macro_time(k)}
            row.update(window_features(self.logger.counts[k], self.logger.ici[k], self.mus))
            if rolling is not None:
                row.update(rolling[k])
            row.update(self.labels(k))
            rows.append(row)

        det = self.bob.qsdetector.detectors
        pulses = int(self.logger.counts.sum())
        meta = {
            "wall_s": wall,
            "pulses": pulses,
            "pulses_per_s": pulses / wall if wall > 0 else 0.0,
            "bb84_error_rates": list(map(float, alice_bb84.error_rates)),
            "bb84_key_bits": len(alice_bb84.error_rates) * cfg.bb84_keylen + len(alice_bb84.key_bits),
            "detector_clicks": int(sum(d.n_clicks for d in det)),
            "afterpulses": int(sum(d.n_afterpulses for d in det)),
            "afterpulses_lost": int(sum(d.n_afterpulses_lost for d in det)),
            "logged_batches": int(self.bob.protocol_stack[0].n_logged_batches),
            "out_of_window_batches": int(self.logger.out_of_window_batches),
            "gap_ps": clock.gap_ps, "qdelay_ps": self.qdelay, "cdelay_ps": self.cdelay,
        }
        return ScenarioResult(cfg, rows, self.logger.counts.copy(), self.logger.ici.copy(), meta)

    def labels(self, k: int) -> dict:
        lab = dict(LABEL_DEFAULTS)
        for src in self.effects + self.injectors:
            lab.update(src.window_labels(k))
        active = [name for flag, name in ATTACK_FLAGS if lab[flag]]
        lab["attack"] = "+".join(active) if active else "none"
        lab["is_attack"] = bool(active)
        return lab


def run_scenario(cfg: ScenarioConfig) -> ScenarioResult:
    return Link(cfg).run()
