"""Benign noise sources that SeQUeNCe does not model.

PolarizationDrift  slow, time-varying polarization transformation in the fiber (N1)
RamanSource        photons scattered from classical traffic in the same fiber (N2)

Dark counts (N3) are SeQUeNCe's own (Detector.dark_count), drawn from a per-detector stream.
"""

from __future__ import annotations

import numpy as np

from .channel import ChannelEffect
from .config import DriftConfig, LinkConfig, RamanConfig
from .injector import NoisePhotonInjector
from .timing import diurnal, ou_path, tracked

PLANCK = 6.62607015e-34
LIGHT_SPEED = 2.99792458e8


def drift_unitary(theta: float, phi: float, chi: float = 0.0) -> np.ndarray:
    """Fiber birefringence as rotations about the three Poincare axes.

        U = R_S3(theta) @ R_S1(phi) @ R_S2(chi)
        R_S3(theta) = [[cos, -sin], [sin, cos]]               Z and X errors, sin^2(theta)
        R_S1(phi)   = diag(1, e^{i phi})                       X error sin^2(phi / 2)
        R_S2(chi)   = [[cos, -i sin], [-i sin, cos]]           Z error sin^2(chi)

    Together they reach every polarization transformation, so benign drift can
    make either basis the noisier one.
    """
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]], dtype=complex)
    ret = np.diag([1.0, np.exp(1j * phi)])
    cx, sx = np.cos(chi), np.sin(chi)
    ret45 = np.array([[cx, -1j * sx], [-1j * sx, cx]], dtype=complex)
    return rot @ ret @ ret45


def basis_errors(u: np.ndarray) -> tuple[float, float]:
    """Per-photon error probability in the Z and X bases after unitary u."""
    h, v = np.array([1, 0]), np.array([0, 1])
    plus, minus = np.array([1, 1]) / np.sqrt(2), np.array([1, -1]) / np.sqrt(2)
    return float(abs(v.conj() @ u @ h) ** 2), float(abs(minus.conj() @ u @ plus) ** 2)


def apply_unitary(photon, u: np.ndarray) -> None:
    a, b = photon.quantum_state.state
    photon.quantum_state.state = (complex(u[0, 0] * a + u[0, 1] * b),
                                  complex(u[1, 0] * a + u[1, 1] * b))


class PolarizationDrift(ChannelEffect):
    stage = "post_loss"

    def __init__(self, cfg: DriftConfig, macro_times: np.ndarray, seed: np.random.SeedSequence):
        n = len(macro_times)
        dt = macro_times[1] - macro_times[0] if n > 1 else 1.0
        r_theta, r_phi, r_chi = (np.random.default_rng(s) for s in seed.spawn(3))
        tp = cfg.tracking_period_s
        self.theta = (cfg.theta_offset
                      + diurnal(macro_times, cfg.diurnal_amplitude, cfg.diurnal_phase_s)
                      + tracked(ou_path(n, dt, cfg.theta_sigma, cfg.theta_tau_s, r_theta), macro_times, tp))
        self.phi = cfg.phase_offset + tracked(ou_path(n, dt, cfg.phase_sigma, cfg.phase_tau_s, r_phi),
                                              macro_times, tp)
        self.chi = cfg.chi_offset + tracked(ou_path(n, dt, cfg.chi_sigma, cfg.chi_tau_s, r_chi),
                                            macro_times, tp)
        self._u = [drift_unitary(t, p, c) for t, p, c in zip(self.theta, self.phi, self.chi)]

    def apply(self, photon, t_ps: int, window: int) -> None:
        if 0 <= window < len(self._u):
            apply_unitary(photon, self._u[window])

    def expected_qber(self, k: int) -> tuple[float, float]:
        """Per-photon drift error in Z and X for window k (measured QBER is slightly
        lower because multi-photon pulses turn some errors into discarded double clicks)."""
        return basis_errors(self._u[k])

    def window_labels(self, k: int) -> dict:
        ez, ex = self.expected_qber(k)
        return {"drift_theta": float(self.theta[k]), "drift_phi": float(self.phi[k]),
                "drift_chi": float(self.chi[k]), "drift_err_z": ez, "drift_err_x": ex}


def raman_rate_per_mw(cfg: RamanConfig, link: LinkConfig) -> float:
    """In-gate Raman photon rate at Bob per mW of classical launch power (photons/s)."""
    if cfg.rate_per_mw is not None:
        return cfg.rate_per_mw
    photons_per_mw = 1e-3 / (PLANCK * LIGHT_SPEED / (cfg.wavelength_nm * 1e-9))
    L = link.distance_km
    alpha = link.attenuation_db_per_km * np.log(10) / 10          # 1/km
    if cfg.direction == "co":
        geometry = L * np.exp(-alpha * L)
    else:
        geometry = (1 - np.exp(-2 * alpha * L)) / (2 * alpha) if alpha > 0 else L
    return float(photons_per_mw * cfg.beta_per_km_nm * cfg.filter_bw_nm * geometry * cfg.gate_fraction)


def traffic_power(cfg: RamanConfig, t: np.ndarray, seed: np.random.SeedSequence) -> np.ndarray:
    """Classical launch power per window (mW): lit-channel steps, small wobble, optional diurnal."""
    n = len(t)
    dt = t[1] - t[0] if n > 1 else 1.0
    r_jump, r_size, r_ou = (np.random.default_rng(s) for s in seed.spawn(3))
    jumps = r_jump.poisson(cfg.jump_rate_per_hour * dt / 3600.0, size=n)
    sizes = r_size.normal(0.0, cfg.jump_size, size=n)
    level = np.empty(n)
    current = r_size.normal(0.0, cfg.jump_size)             # stationary start
    for i in range(n):
        if i > 0 and jumps[i]:
            current = sizes[i]                               # a reconfiguration: new lit-channel load
        level[i] = current
    rel = (np.exp(level - cfg.jump_size ** 2 / 2)            # mean 1
           * (1 + ou_path(n, dt, cfg.power_fluct_frac, cfg.power_fluct_tau_s, r_ou))
           * (1 + diurnal(t, cfg.power_diurnal_frac, cfg.power_diurnal_phase_s)))
    return np.clip(cfg.power_mw_mean * rel, 0.0, None)


class RamanSource(NoisePhotonInjector):
    label_prefix = "raman"

    def __init__(self, name, timeline, bob, clock, rng, qchannel_delay_ps, cfg: RamanConfig,
                 link: LinkConfig, macro_times: np.ndarray, traj_seed: np.random.SeedSequence):
        super().__init__(name, timeline, bob, clock, rng, qchannel_delay_ps)
        self.power_mw = traffic_power(cfg, macro_times, traj_seed)
        self.rate_per_mw = raman_rate_per_mw(cfg, link)

    def mean_rate(self) -> float:
        return float(self.rate_per_mw * self.power_mw.mean())

    def rate_for_window(self, k: int) -> float:
        return self.rate_per_mw * self.power_mw[k]

    def window_labels(self, k: int) -> dict:
        return {"raman_power_mw": float(self.power_mw[k]), "raman_rate": float(self.rates[k]),
                "raman_injected": int(self.injected[k])}
