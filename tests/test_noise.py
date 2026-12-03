"""Benign noise: drift (N1), Raman (N2), dark counts (N3)."""

import numpy as np

from conftest import (P_CLICK_FAST, FixedAngleRng, fast_cfg, mean, pooled, single_click_qber)
from qkd_bench import LinkConfig, Link, RamanConfig, run_scenario
from qkd_bench.noise import basis_errors, drift_unitary, raman_rate_per_mw


def test_rotation_drift_hits_both_bases_and_leaves_a_correlation():
    theta = 0.2
    r = run_scenario(fast_cfg(**{"drift.enabled": True, "drift.theta_offset": theta,
                                 "window.n_windows": 8}))
    e = np.sin(theta) ** 2                            # per-photon error 3.95 %
    expected = single_click_qber(e)                   # 3.81 % after double-click discard
    assert abs(pooled(r, "qber_z") - expected) < 0.005
    assert abs(pooled(r, "qber_x") - expected) < 0.005
    # discarded rounds: C_ZX = +sin(2 theta), C_XZ = -sin(2 theta)
    assert abs(mean(r, "corr_zx") - np.sin(2 * theta)) < 0.04
    assert abs(mean(r, "corr_xz") + np.sin(2 * theta)) < 0.04
    assert all(abs(row["drift_err_z"] - e) < 1e-9 for row in r.rows)


def test_phase_drift_hits_only_x_basis():
    phi = 0.6
    r = run_scenario(fast_cfg(**{"drift.enabled": True, "drift.phase_offset": phi}))
    assert pooled(r, "qber_z") < 0.002
    assert abs(pooled(r, "qber_x") - single_click_qber(np.sin(phi / 2) ** 2)) < 0.008   # ~8.4 %


def test_chi_drift_hits_only_z_basis():
    chi = 0.25
    r = run_scenario(fast_cfg(**{"drift.enabled": True, "drift.chi_offset": chi}))
    assert pooled(r, "qber_x") < 0.002
    assert abs(pooled(r, "qber_z") - single_click_qber(np.sin(chi) ** 2)) < 0.008


def test_drift_unitary_reaches_both_orderings_of_basis_errors():
    ez, ex = basis_errors(drift_unitary(0.0, 0.0, 0.3))
    assert ez > ex
    ez, ex = basis_errors(drift_unitary(0.0, 0.6, 0.0))
    assert ex > ez


def test_combined_drift_matches_expected_errors():
    r = run_scenario(fast_cfg(**{"drift.enabled": True, "drift.theta_offset": 0.1,
                                 "drift.phase_offset": 0.3, "drift.chi_offset": -0.2,
                                 "window.n_windows": 6}))
    ez, ex = r.rows[0]["drift_err_z"], r.rows[0]["drift_err_x"]
    assert abs(pooled(r, "qber_z") - single_click_qber(ez)) < 0.006
    assert abs(pooled(r, "qber_x") - single_click_qber(ex)) < 0.006


def test_drift_is_applied_to_the_right_window():
    # theta alternates 0, 0.35, 0, 0.35: an off-by-one window index would show up at once
    link = Link(fast_cfg(**{"drift.enabled": True}))
    d = link.drift
    d.theta = np.array([0.0, 0.35, 0.0, 0.35])
    d._u = [drift_unitary(t, 0.0, 0.0) for t in d.theta]
    r = link.run()
    q = [row["qber_z"] for row in r.rows]
    assert q[0] == 0.0 and q[2] == 0.0
    assert abs(q[1] - single_click_qber(np.sin(0.35) ** 2)) < 0.02
    assert abs(q[3] - single_click_qber(np.sin(0.35) ** 2)) < 0.02


def test_tracking_resets_drift():
    r = run_scenario(fast_cfg(**{"drift.enabled": True, "drift.theta_sigma": 0.3,
                                 "drift.theta_tau_s": 50.0, "drift.tracking_period_s": 3.0,
                                 "window.n_windows": 9, "window.batches_per_window": 1}))
    theta = [row["drift_theta"] for row in r.rows]
    assert theta[0] == 0.0 and theta[3] == 0.0 and theta[6] == 0.0
    assert any(abs(t) > 0 for t in theta)


def test_raman_adds_random_clicks():
    rate = 2e7                                        # photons/s at Bob -> 0.02 per slot
    r = run_scenario(fast_cfg(**{"raman.enabled": True, "raman.rate_per_mw": rate,
                                 "raman.power_mw_mean": 1.0, "raman.jump_size": 0.0,
                                 "raman.power_fluct_frac": 0.0}))
    p_noise = 1 - np.exp(-rate / 1e9 * 0.5)
    expected_qber = 0.5 * p_noise / (P_CLICK_FAST + p_noise)          # ~5.8 %
    assert abs(pooled(r) - expected_qber) < 0.01
    assert abs(mean(r, "click_rate") - (P_CLICK_FAST + p_noise)) < 0.004
    assert abs(mean(r, "corr_zx")) < 0.05
    assert all(row["raman_injected"] > 0 for row in r.rows)


def test_noise_photons_hit_bobs_slots_in_his_basis():
    # H-polarized "Raman" photons: in Bob's Z slots only detector 0 may click
    link = Link(fast_cfg(**{"raman.enabled": True, "raman.rate_per_mw": 5e7,
                            "raman.jump_size": 0.0, "raman.power_fluct_frac": 0.0,
                            "link.attenuation_db_per_km": 100.0}))       # no signal at all
    link.raman.rng = FixedAngleRng(link.raman.rng)
    r = link.run()
    c = r.counts.sum(axis=(0, 1, 2, 4))        # [b_basis, outcome]
    assert c[0, 1] > 500 and c[0, 2] == 0      # Z: only detector 0
    assert abs(c[1, 1] / (c[1, 1] + c[1, 2]) - 0.5) < 0.05     # X: 50/50


def test_raman_follows_traffic():
    r = run_scenario(fast_cfg(**{"raman.enabled": True, "raman.rate_per_mw": 2e7,
                                 "raman.power_fluct_frac": 0.5, "raman.power_fluct_tau_s": 3.0,
                                 "raman.jump_size": 0.0, "window.n_windows": 8}))
    power = np.array([row["raman_power_mw"] for row in r.rows])
    q = np.array([row["qber"] for row in r.rows])
    assert power.std() > 0.1
    assert np.corrcoef(power, q)[0, 1] > 0.8


def test_raman_rate_depends_on_distance_and_direction():
    cfg = RamanConfig(direction="co")
    a = raman_rate_per_mw(cfg, LinkConfig(distance_km=20))
    b = raman_rate_per_mw(cfg, LinkConfig(distance_km=80))
    alpha = 0.2 * np.log(10) / 10
    assert abs(a / b - (20 * np.exp(-alpha * 20)) / (80 * np.exp(-alpha * 80))) < 1e-9
    counter = RamanConfig(direction="counter")
    # backward Raman saturates with distance; forward peaks near 1/alpha and then falls
    assert raman_rate_per_mw(counter, LinkConfig(distance_km=80)) > raman_rate_per_mw(counter, LinkConfig(distance_km=20))
    assert b < a


def test_dark_counts_raise_vacuum_yield():
    dark = 1e6                                         # per detector, per second
    r = run_scenario(fast_cfg(**{"source.decoy_enabled": True, "detector.dark_count_rate": dark,
                                 "window.n_windows": 6}))
    y0 = np.mean([row["gain_vacuum"] for row in r.rows])
    expected = 1 - np.exp(-2 * dark * 1e-9)            # two detectors, 1 ns slots
    assert abs(y0 / expected - 1) < 0.35
