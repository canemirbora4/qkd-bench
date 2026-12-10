"""Attack models.

InterceptResend  (A1) Eve at Alice's output measures pulses in a random basis and resends
PartialJammer    (A2) Eve injects unpolarized photons at Bob, raising QBER under the abort threshold
LossAttack       (A3) low-rate DoS: extra channel loss in bursts (Dai et al., Photonics 2022)
FaradayAttack    (A4) Eve rotates the polarization, e.g. by a magnetic field (Daschner et al. 2019)

All follow a schedule (on/off over macro time). InterceptResend and
PartialJammer also have an adaptive "cap" policy. Adaptive attackers only use
public information: the QBER disclosed for earlier windows (see logger.py).
They share one Adversary, so when several attacks run together they split one
QBER budget instead of each filling it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import numpy as np
from sequence.components.photon import Photon
from sequence.utils.encoding import polarization

from .channel import ChannelEffect
from .config import FaradayConfig, InterceptResendConfig, JammerConfig, LossAttackConfig
from .injector import NoisePhotonInjector
from .noise import apply_unitary, basis_errors, drift_unitary

if TYPE_CHECKING:
    from .logger import PulseLogger

_BASES = polarization["bases"]


class Adversary:
    """What Eve knows and has done: shared by all attacks of one scenario.

    QBER model used for planning (e = natural QBER, f = intercept-resend fraction,
    eF = Faraday error, d = jammer increase):
        q = e (1 - f/2) + f/4 + eF + d
    (intercept-resend replaces a fraction f of the natural errors with 50%-random
    ones in the wrong-basis half). Close to the simulator for small e and d.
    """

    def __init__(self, logger: Optional["PulseLogger"]):
        self.logger = logger
        self.ir: Optional[InterceptResend] = None
        self.jammer: Optional[PartialJammer] = None
        self.faraday: Optional[FaradayAttack] = None

    def ir_fraction(self, k: int) -> float:
        return self.ir.used_fraction(k) if self.ir else 0.0

    def jam_increase(self, k: int) -> float:
        return float(self.jammer.target[k]) if self.jammer else 0.0

    def faraday_err(self, k: int) -> float:
        return self.faraday.err(k) if self.faraday else 0.0

    def natural_qber(self, before: int, now: int, history: int = 3) -> Optional[tuple[int, float]]:
        """(latest public window, estimated natural QBER), or None if nothing is public.

        The estimate removes Eve's own contribution from each of the last `history`
        disclosed windows and averages them, which damps the window-to-window
        statistical noise that a single window would feed back into her choice.
        """
        estimates, latest = [], None
        for _ in range(history):
            got = self.logger.latest_public_qber(before, now)
            if got is None:
                break
            j, q = got
            latest = j if latest is None else latest
            f, d, ef = self.ir_fraction(j), self.jam_increase(j), self.faraday_err(j)
            estimates.append((q - f / 4 - d - ef) / (1 - f / 2))
            before = j
        if latest is None:
            return None
        return latest, float(np.clip(np.mean(estimates), 0.0, 0.5))


class InterceptResend(ChannelEffect):
    """Intercept-resend on a fraction of non-empty pulses.

    Decisions are made per pulse, not per photon: the photons of one pulse share
    an emission time and reach the channel back to back, and all of them get
    Eve's choice. Eve measures the first photon in a random basis and prepares
    every photon of that pulse in the state she measured, so the photon number
    (and Bob's click rate) is unchanged. She sits before the fiber loss.
    """

    stage = "pre_loss"

    def __init__(self, cfg: InterceptResendConfig, active: np.ndarray, rng: np.random.Generator,
                 adversary: Adversary):
        self.cfg = cfg
        self.active = active
        self.rng = rng
        self.adv = adversary
        adversary.ir = self
        n = len(active)
        self.fraction = np.full(n, np.nan)       # fraction chosen per window (filled lazily)
        self.info_window = np.full(n, -1)        # public window the cap policy used
        self.pulses_seen = np.zeros(n, dtype=np.int64)
        self.pulses_attacked = np.zeros(n, dtype=np.int64)
        self._last_t = None
        self._attack = False
        self._state = None

    def used_fraction(self, k: int) -> float:
        return 0.0 if np.isnan(self.fraction[k]) else float(self.fraction[k])

    def _decide(self, k: int, now: int) -> float:
        if not self.active[k]:
            return 0.0
        f = self.cfg.fraction
        if self.cfg.policy == "cap":
            est = self.adv.natural_qber(before=k, now=now)
            if est is None:
                return 0.0                       # nothing disclosed yet: stay quiet
            j, e = est
            self.info_window[k] = j
            room = self.cfg.qber_cap - self.cfg.margin - e - self.adv.faraday_err(k)
            f = float(np.clip(room / (0.25 - e / 2), 0.0, self.cfg.fraction))
        return f if f >= self.cfg.min_fraction else 0.0

    def apply(self, photon, t_ps: int, window: int) -> None:
        if not 0 <= window < len(self.active):
            return
        if t_ps != self._last_t:                         # first photon of a new pulse
            if self._last_t is not None and t_ps < self._last_t:
                raise RuntimeError("photons must reach Eve in emission order")
            self._last_t = t_ps
            if np.isnan(self.fraction[window]):
                self.fraction[window] = self._decide(window, t_ps)
            self.pulses_seen[window] += 1
            f = self.fraction[window]
            self._attack = f > 0 and self.rng.random() < f
            if self._attack:
                self.pulses_attacked[window] += 1
                eve_basis = int(self.rng.integers(2))
                outcome = Photon.measure(_BASES[eve_basis], photon, self.rng)
                self._state = _BASES[eve_basis][outcome]
        if self._attack:
            photon.quantum_state.state = self._state

    def window_labels(self, k: int) -> dict:
        f = self.used_fraction(k)
        seen = self.pulses_seen[k]
        return {"ir_scheduled": bool(self.active[k]),
                "ir_active": bool(f > 0 and self.pulses_attacked[k] > 0),
                "ir_fraction": f,
                "ir_attacked_share": float(self.pulses_attacked[k] / seen) if seen else 0.0,
                "ir_info_window": int(self.info_window[k])}


def jammed_qber_increase(p_n: float, p_s: float, e0: float = 0.0) -> float:
    """QBER increase from jam clicks (probability p_n per tick, random detector) on top of
    background clicks (probability p_s per tick, QBER e0).

    When both occur in one tick, half the time they hit the same detector (one click with
    the background bit) and half the time they make a double click, which BB84 discards:
        A = p_s (1 - p_n / 2),  B = (1 - p_s) p_n,  increase = B (1/2 - e0) / (A + B)
    """
    a = p_s * (1 - p_n / 2)
    b = (1 - p_s) * p_n
    return b * (0.5 - e0) / (a + b)


def jam_click_prob(delta: float, p_s: float, e0: float = 0.0) -> float:
    """Jam click probability per tick that raises the QBER by `delta` (inverse of jammed_qber_increase)."""
    return delta * p_s / ((1 - p_s) * (0.5 - e0 - delta) + delta * p_s / 2)


class PartialJammer(NoisePhotonInjector):
    """Noise injection calibrated to a target increase of the pooled sifted QBER.

    A jam photon that clicks gives a random bit. With p_s the click probability
    per slot from everything else (signal, dark counts, Raman) and e0 the QBER
    without jamming, the jam click probability comes from jam_click_prob, which
    includes ticks where a jam click and a background click coincide. Dividing
    by the detector efficiency gives the photon rate. The fixed policy assumes
    e0 = 0 (the realized increase is then (1 - 2 e0) times the target); the cap
    policy uses its estimate of e0. Dead time thins all clicks alike and cancels.
    """

    label_prefix = "jam"

    def __init__(self, name, timeline, bob, clock, rng, qchannel_delay_ps, cfg: JammerConfig,
                 active: np.ndarray, background_click_prob: float, detector_efficiency: float,
                 adversary: Adversary):
        super().__init__(name, timeline, bob, clock, rng, qchannel_delay_ps)
        self.cfg = cfg
        self.active = active
        self.p_s = background_click_prob
        self.eta = detector_efficiency
        self.adv = adversary
        adversary.jammer = self
        self.target = np.zeros(clock.n_windows)
        self.info_window = np.full(clock.n_windows, -1)

    def rate_for_increase(self, delta: float, e0: float = 0.0) -> float:
        if delta <= 0:
            return 0.0
        if delta >= 0.5 - e0:
            raise ValueError(f"QBER increase {delta} impossible with baseline QBER {e0}")
        p_j = jam_click_prob(delta, self.p_s, e0)
        if p_j >= 1:
            raise ValueError(f"QBER increase {delta} needs a jam click probability >= 1")
        photons_per_slot = -np.log1p(-p_j) / self.eta
        return photons_per_slot * self.clock.frequency

    def rate_for_window(self, k: int) -> float:
        self.target[k] = 0.0
        if not self.active[k]:
            return 0.0
        delta, e0 = self.cfg.target_qber_increase, 0.0
        if self.cfg.policy == "cap":
            now = self.timeline.now()
            est = self.adv.natural_qber(before=k, now=now)
            if est is None:
                return 0.0
            j, e = est
            self.info_window[k] = j
            f = self.adv.ir_fraction(k)                  # already chosen: Eve's IR acts earlier
            e0 = e * (1 - f / 2) + f / 4 + self.adv.faraday_err(k)
            room = self.cfg.qber_cap - self.cfg.margin - e0
            delta = float(np.clip(room, 0.0, delta))
        if delta < self.cfg.min_increase:
            return 0.0
        self.target[k] = delta
        return self.rate_for_increase(delta, e0)

    def window_labels(self, k: int) -> dict:
        return {"jam_scheduled": bool(self.active[k]),
                "jam_active": bool(self.target[k] > 0 and self.injected[k] > 0),
                "jam_target_increase": float(self.target[k]),
                "jam_rate": float(self.rates[k]),
                "jam_injected": int(self.injected[k]),
                "jam_info_window": int(self.info_window[k])}


class LossAttack(ChannelEffect):
    """Extra fiber loss while the schedule is on (low-rate denial of service)."""

    stage = "pre_loss"

    def __init__(self, cfg: LossAttackConfig, active: np.ndarray, rng: np.random.Generator):
        self.cfg = cfg
        self.active = active
        self.rng = rng
        self.keep = 10 ** (-cfg.extra_loss_db / 10)

    def apply(self, photon, t_ps: int, window: int) -> None:
        # Drawn for every photon so the stream does not depend on the schedule.
        u = self.rng.random()
        if 0 <= window < len(self.active) and self.active[window] and u >= self.keep:
            photon.lost = True

    def window_labels(self, k: int) -> dict:
        on = bool(self.active[k])
        return {"loss_active": on, "loss_extra_db": self.cfg.extra_loss_db if on else 0.0}


class FaradayAttack(ChannelEffect):
    """Coherent polarization rotation by Eve while the schedule is on."""

    stage = "pre_loss"

    def __init__(self, cfg: FaradayConfig, active: np.ndarray, adversary: Adversary):
        self.cfg = cfg
        self.active = active
        self.u = drift_unitary(cfg.rotation_rad, 0.0, 0.0)
        self._err = basis_errors(self.u)[0]
        adversary.faraday = self

    def err(self, k: int) -> float:
        return self._err if self.active[k] else 0.0

    def apply(self, photon, t_ps: int, window: int) -> None:
        if 0 <= window < len(self.active) and self.active[window]:
            apply_unitary(photon, self.u)

    def window_labels(self, k: int) -> dict:
        on = bool(self.active[k])
        return {"faraday_active": on, "faraday_rotation": self.cfg.rotation_rad if on else 0.0}
