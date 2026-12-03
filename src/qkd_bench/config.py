"""Scenario configuration.

Every knob of a simulation run lives here, so a scenario can be saved as JSON,
shared, and reproduced exactly. Defaults describe a 50 km metro link with a
GHz-clocked decoy-state BB84 system and InGaAs-like detectors. Invalid values
raise ValueError when the config is built.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass, MISSING
from typing import Any, Optional


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


@dataclass
class SourceConfig:
    frequency: float = 1e9          # pulses per second
    mu_signal: float = 0.5          # mean photon number of signal pulses
    mu_decoy: float = 0.1
    mu_vacuum: float = 0.0          # must be 0: the decoy estimates assume a true vacuum
    p_signal: float = 0.8           # probability that a pulse is signal / decoy / vacuum
    p_decoy: float = 0.15
    p_vacuum: float = 0.05
    decoy_enabled: bool = True      # False: every pulse is a signal pulse

    def __post_init__(self):
        _require(self.frequency > 0, "source.frequency must be > 0")
        _require(self.mu_signal > 0, "source.mu_signal must be > 0")
        if self.decoy_enabled:
            _require(0 < self.mu_decoy < self.mu_signal, "need 0 < mu_decoy < mu_signal")
            _require(self.mu_vacuum == 0, "mu_vacuum must be 0 (vacuum + weak decoy method)")
            probs = (self.p_signal, self.p_decoy, self.p_vacuum)
            _require(all(p > 0 for p in probs), "intensity probabilities must all be > 0")
            _require(abs(sum(probs) - 1) < 1e-9, "intensity probabilities must sum to 1")

    def intensities(self) -> tuple[list[float], list[float]]:
        if not self.decoy_enabled:
            return [self.mu_signal], [1.0]
        return ([self.mu_signal, self.mu_decoy, self.mu_vacuum],
                [self.p_signal, self.p_decoy, self.p_vacuum])


@dataclass
class LinkConfig:
    distance_km: float = 50.0
    attenuation_db_per_km: float = 0.2
    classical_delay_ps: Optional[int] = None   # None: computed from distance

    def __post_init__(self):
        _require(self.distance_km > 0, "link.distance_km must be > 0")
        _require(self.attenuation_db_per_km >= 0, "link.attenuation_db_per_km must be >= 0")
        _require(self.classical_delay_ps is None or self.classical_delay_ps > 0,
                 "link.classical_delay_ps must be > 0 (or None to use the distance)")

    def transmittance(self) -> float:
        return 10 ** (-self.attenuation_db_per_km * self.distance_km / 10)


@dataclass
class DetectorConfig:
    efficiency: float = 0.25
    dark_count_rate: float = 1e3     # false clicks per second, per detector
    dead_time_ns: float = 10.0
    time_resolution_ps: int = 150
    afterpulse_prob: float = 0.02    # probability that a click triggers an afterpulse after the dead time
    afterpulse_tau_ns: float = 50.0  # mean afterpulse delay after the dead time ends

    def __post_init__(self):
        _require(0 < self.efficiency <= 1, "detector.efficiency must be in (0, 1]")
        _require(self.dark_count_rate >= 0, "detector.dark_count_rate must be >= 0")
        _require(self.dead_time_ns >= 0, "detector.dead_time_ns must be >= 0")
        _require(self.time_resolution_ps > 0, "detector.time_resolution_ps must be > 0")
        _require(0 <= self.afterpulse_prob < 1, "detector.afterpulse_prob must be in [0, 1)")
        _require(self.afterpulse_tau_ns > 0, "detector.afterpulse_tau_ns must be > 0")


@dataclass
class ScheduleConfig:
    """When an attack is switched on, in real (macro) time.

    mode:
      always   - active in every window
      never    - never active
      periodic - on for `duty` of every `period_s`, shifted by `phase_s`
      random   - two-state Markov chain with mean on/off durations
      after    - active from `start_s` onwards
    """
    mode: str = "always"
    period_s: float = 60.0
    duty: float = 0.5
    phase_s: float = 0.0
    mean_on_s: float = 30.0
    mean_off_s: float = 60.0
    start_s: float = 0.0

    def __post_init__(self):
        _require(self.mode in ("always", "never", "periodic", "random", "after"),
                 f"unknown schedule mode {self.mode!r}")


@dataclass
class DriftConfig:
    """Polarization drift as three rotation angles (radians) on the Poincare sphere.

      theta  rotation about S3 (linear rotation): errors in Z and X
      phi    retardance about S1 (H/V phase):     errors in X only
      chi    retardance about S2 (+45/-45 phase): errors in Z only

    Each is offset + Ornstein-Uhlenbeck fluctuation (theta also has an optional
    diurnal term). With `tracking_period_s` set, the residual misalignment is
    reset to zero every period, as an active polarization controller would do.
    """
    enabled: bool = False
    theta_offset: float = 0.0
    theta_sigma: float = 0.0
    theta_tau_s: float = 300.0
    phase_offset: float = 0.0
    phase_sigma: float = 0.0
    phase_tau_s: float = 300.0
    chi_offset: float = 0.0
    chi_sigma: float = 0.0
    chi_tau_s: float = 300.0
    diurnal_amplitude: float = 0.0   # added to theta, 24 h period
    diurnal_phase_s: float = 0.0
    tracking_period_s: Optional[float] = None

    def __post_init__(self):
        for name in ("theta", "phase", "chi"):
            _require(getattr(self, f"{name}_sigma") >= 0, f"drift.{name}_sigma must be >= 0")
            _require(getattr(self, f"{name}_tau_s") > 0, f"drift.{name}_tau_s must be > 0")
        _require(self.tracking_period_s is None or self.tracking_period_s > 0,
                 "drift.tracking_period_s must be > 0 or None")


@dataclass
class RamanConfig:
    """Raman photons scattered from classical traffic in the same fiber.

    Physical model (Eraerds et al. NJP 2010; Patel et al. PRX 2012). Photon rate
    at Bob, inside his detection gate:

      co-propagating:      N = P/(h nu) * beta * dlambda * L * exp(-alpha L) * gate_fraction
      counter-propagating: N = P/(h nu) * beta * dlambda * (1 - exp(-2 alpha L)) / (2 alpha) * gate_fraction

    P is the classical launch power, beta the effective Raman coefficient at the
    quantum channel's detuning, dlambda Bob's filter bandwidth, gate_fraction the
    effective gate width divided by the pulse period. Set `rate_per_mw` to bypass
    the physics and give the in-gate rate per mW directly.

    Launch power follows lit-channel changes: steps at random times (rate
    `jump_rate_per_hour`, log-normal size `jump_size`) plus a small OU wobble and
    an optional diurnal term. Average optical power does not follow data load.
    """
    enabled: bool = False
    direction: str = "co"
    beta_per_km_nm: float = 1e-10
    filter_bw_nm: float = 0.8
    gate_fraction: float = 0.1
    wavelength_nm: float = 1550.0
    rate_per_mw: Optional[float] = None
    power_mw_mean: float = 1.0
    jump_rate_per_hour: float = 1.0
    jump_size: float = 0.3
    power_fluct_frac: float = 0.02
    power_fluct_tau_s: float = 60.0
    power_diurnal_frac: float = 0.0
    power_diurnal_phase_s: float = 0.0

    def __post_init__(self):
        _require(self.direction in ("co", "counter"), "raman.direction must be 'co' or 'counter'")
        _require(self.beta_per_km_nm >= 0 and self.filter_bw_nm > 0, "raman beta/filter invalid")
        _require(0 < self.gate_fraction <= 1, "raman.gate_fraction must be in (0, 1]")
        _require(self.rate_per_mw is None or self.rate_per_mw >= 0, "raman.rate_per_mw must be >= 0")
        _require(self.power_mw_mean >= 0, "raman.power_mw_mean must be >= 0")
        _require(self.jump_rate_per_hour >= 0 and self.jump_size >= 0, "raman jump settings invalid")
        _require(self.power_fluct_frac >= 0 and self.power_fluct_tau_s > 0, "raman fluctuation invalid")


@dataclass
class InterceptResendConfig:
    """Eve measures a fraction of non-empty pulses in a random basis and resends.

    `fraction` is the share of non-empty pulses attacked (empty pulses carry
    nothing; in expectation this equals the share of all pulses).

    policy:
      fixed - intercept `fraction` of pulses while the schedule is on
      cap   - adaptive: choose the fraction each window so that the public QBER
              stays at `qber_cap - margin`, estimating natural noise from the
              QBER disclosed for the previous window (never more than `fraction`)
    Fractions below `min_fraction` are treated as 0 (no attack, no label).
    """
    enabled: bool = False
    fraction: float = 0.2
    policy: str = "fixed"
    qber_cap: float = 0.11
    margin: float = 0.01
    min_fraction: float = 0.02
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)

    def __post_init__(self):
        _require(0 <= self.fraction <= 1, "intercept_resend.fraction must be in [0, 1]")
        _require(self.policy in ("fixed", "cap"), f"unknown intercept-resend policy {self.policy!r}")
        _require(0 < self.qber_cap < 0.5 and 0 <= self.margin < self.qber_cap, "cap/margin invalid")
        _require(0 <= self.min_fraction <= 1, "intercept_resend.min_fraction must be in [0, 1]")


@dataclass
class JammerConfig:
    """Eve injects unpolarized photons at Bob to raise QBER without aborting.

    The photon rate is calibrated so that the pooled sifted QBER (all intensity
    classes) rises by about `target_qber_increase` while the schedule is on,
    given the link's signal, dark-count and Raman click rates. With policy `cap`
    the increase is reduced so the public QBER stays near `qber_cap - margin`.
    Increases below `min_increase` are treated as 0.
    """
    enabled: bool = False
    target_qber_increase: float = 0.03
    policy: str = "fixed"
    qber_cap: float = 0.11
    margin: float = 0.01
    min_increase: float = 0.005
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)

    def __post_init__(self):
        _require(0 <= self.target_qber_increase < 0.4, "jammer.target_qber_increase must be in [0, 0.4)")
        _require(self.policy in ("fixed", "cap"), f"unknown jammer policy {self.policy!r}")
        _require(0 < self.qber_cap < 0.5 and 0 <= self.margin < self.qber_cap, "cap/margin invalid")
        _require(self.min_increase >= 0, "jammer.min_increase must be >= 0")


@dataclass
class LossAttackConfig:
    """Low-rate denial of service by lowering channel transmittance (Dai et al. 2022).

    While the schedule is on, Eve adds `extra_loss_db` to the fiber. The QBER
    does not change; the click rate and key rate drop.
    """
    enabled: bool = False
    extra_loss_db: float = 3.0
    schedule: ScheduleConfig = field(default_factory=lambda: ScheduleConfig(mode="periodic"))

    def __post_init__(self):
        _require(self.extra_loss_db > 0, "loss_attack.extra_loss_db must be > 0")


@dataclass
class FaradayConfig:
    """Polarization rotation imposed by Eve, e.g. with a magnetic field on the fiber
    (Faraday rotation, Daschner et al. 2019). A coherent rotation by `rotation_rad`
    about S3 while the schedule is on: errors in both bases, no extra clicks.
    """
    enabled: bool = False
    rotation_rad: float = 0.25
    schedule: ScheduleConfig = field(default_factory=lambda: ScheduleConfig(mode="periodic"))

    def __post_init__(self):
        _require(self.rotation_rad != 0, "faraday.rotation_rad must be non-zero")


@dataclass
class WindowConfig:
    """How the run is cut into windows.

    One window is `pulses_per_batch * batches_per_window` consecutive pulses.
    Window k stands for the link state at real time k * macro_dt_s: slow
    processes (drift, traffic, attack schedules) advance by macro_dt_s between
    windows and are held constant inside a window. Windows are separated by an
    idle gap in simulation time (`gap_ps`, None = the smallest gap after which the
    previous window's QBER is public; see timing.py).
    """
    n_windows: int = 20
    pulses_per_batch: int = 100_000
    batches_per_window: int = 10
    macro_dt_s: float = 1.0
    gap_ps: Optional[int] = None

    def __post_init__(self):
        _require(self.n_windows >= 1, "window.n_windows must be >= 1")
        _require(self.pulses_per_batch >= 1 and self.batches_per_window >= 1, "window sizes must be >= 1")
        _require(self.macro_dt_s > 0, "window.macro_dt_s must be > 0")
        _require(self.gap_ps is None or self.gap_ps >= 0, "window.gap_ps must be >= 0")


@dataclass
class ScenarioConfig:
    name: str = "baseline"
    seed: int = 0
    bb84_keylen: int = 256          # key size SeQUeNCe's BB84 uses for its own error check
    source: SourceConfig = field(default_factory=SourceConfig)
    link: LinkConfig = field(default_factory=LinkConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    drift: DriftConfig = field(default_factory=DriftConfig)
    raman: RamanConfig = field(default_factory=RamanConfig)
    intercept_resend: InterceptResendConfig = field(default_factory=InterceptResendConfig)
    jammer: JammerConfig = field(default_factory=JammerConfig)
    loss_attack: LossAttackConfig = field(default_factory=LossAttackConfig)
    faraday: FaradayConfig = field(default_factory=FaradayConfig)
    window: WindowConfig = field(default_factory=WindowConfig)

    def __post_init__(self):
        _require(isinstance(self.name, str) and self.name != "", "scenario name must be a non-empty string")
        _require(self.seed >= 0, "seed must be >= 0")
        period = 1e12 / self.source.frequency
        _require(self.detector.time_resolution_ps < period / 2,
                 "detector.time_resolution_ps must be below half the pulse period")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, **kwargs) -> str:
        # numpy scalars (e.g. seeds from np.arange) serialize as plain numbers
        return json.dumps(self.to_dict(), default=lambda o: o.item() if hasattr(o, "item") else str(o),
                          **kwargs)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScenarioConfig":
        return _from_dict(cls, data)

    @classmethod
    def from_json(cls, text: str) -> "ScenarioConfig":
        return cls.from_dict(json.loads(text))


def _from_dict(cls, data: dict[str, Any]):
    kwargs = {}
    names = {f.name: f for f in fields(cls)}
    for key, value in data.items():
        if key not in names:
            raise KeyError(f"unknown field {key!r} for {cls.__name__}")
        f = names[key]
        default = f.default_factory() if f.default_factory is not MISSING else f.default
        if is_dataclass(default) and isinstance(value, dict):
            kwargs[key] = _from_dict(type(default), value)
        else:
            kwargs[key] = value
    return cls(**kwargs)


def updated(cfg: ScenarioConfig, **overrides) -> ScenarioConfig:
    """Copy of `cfg` with dotted-path overrides, e.g. updated(c, **{"link.distance_km": 25})."""
    data = cfg.to_dict()
    for path, value in overrides.items():
        node = data
        parts = path.split(".")
        for p in parts[:-1]:
            if not isinstance(node, dict) or p not in node:
                raise KeyError(f"unknown config path {path!r}")
            node = node[p]
        if not isinstance(node, dict) or parts[-1] not in node:
            raise KeyError(f"unknown config path {path!r}")
        node[parts[-1]] = value
    return ScenarioConfig.from_dict(data)
