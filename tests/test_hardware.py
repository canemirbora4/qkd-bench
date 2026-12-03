"""Decoy source, decoy estimates and the detector model."""

import numpy as np

from conftest import T_25KM, fast_cfg, mean, pooled
from qkd_bench import run_scenario
from qkd_bench.features import decoy_bounds


def test_decoy_yields_match_poisson_model():
    r = run_scenario(fast_cfg(**{"source.decoy_enabled": True, "window.n_windows": 6}))
    eta = T_25KM * 0.5
    for name, mu in (("signal", 0.5), ("decoy", 0.1)):
        expected = 1 - np.exp(-mu * eta)
        assert abs(mean(r, f"gain_{name}") / expected - 1) < 0.1, name
    assert mean(r, "gain_vacuum") == 0.0
    shares = np.array([[row["pulses_signal"], row["pulses_decoy"], row["pulses_vacuum"]] for row in r.rows])
    assert np.allclose(shares.sum(0) / shares.sum(), [0.8, 0.15, 0.05], atol=0.005)


def test_decoy_bounds_formula_against_exact_values():
    # Noiseless 25 km link, eta = T * 0.5: analytic gains, zero errors. The vacuum + weak decoy
    # bound is 0.974 * Y1 here (checked independently with a linear program).
    eta = T_25KM * 0.5
    mus = [0.5, 0.1, 0.0]
    gains = [1 - np.exp(-0.5 * eta), 1 - np.exp(-0.1 * eta), 0.0]
    out = decoy_bounds(mus, gains, [0.0, 0.0, 0.0])
    assert abs(out["y1_lower"] - 0.15405) < 2e-4
    assert out["e1_upper"] == 0.0
    # with a 1% per-photon error (theta = 0.1 drift)
    e = np.sin(0.1) ** 2
    out = decoy_bounds(mus, gains, [e, e, 0.0])
    assert abs(out["e1_upper"] - 0.01122) < 2e-4


def test_decoy_single_photon_bound_is_tight_without_noise():
    r = run_scenario(fast_cfg(**{"source.decoy_enabled": True, "window.n_windows": 6}))
    y1_true = T_25KM * 0.5          # single photon reaches Bob and clicks
    assert 0.9 * y1_true < mean(r, "y1_lower") < 1.05 * y1_true
    assert 0.9 * y1_true < r.rows[-1]["y1_lower_r5"] < 1.05 * y1_true     # pooled: less noisy
    assert mean(r, "skr_asym") > 0


def test_intercept_resend_kills_decoy_key_rate():
    r = run_scenario(fast_cfg(**{"source.decoy_enabled": True, "intercept_resend.enabled": True,
                                 "intercept_resend.fraction": 1.0}))
    assert mean(r, "skr_asym") == 0.0
    assert all(row["e1_upper"] > 0.2 for row in r.rows)


def test_afterpulsing_rate_and_error_signature():
    p = 0.1
    r = run_scenario(fast_cfg(**{"detector.afterpulse_prob": p, "detector.afterpulse_tau_ns": 20.0,
                                 "detector.dead_time_ns": 1.0}))
    share = r.meta["afterpulses"] / r.meta["detector_clicks"]
    # realized share: p per click, minus the few that fall into another click's dead time
    assert abs(share - p) < 0.01
    assert r.meta["afterpulses_lost"] < 0.05 * r.meta["afterpulses"]
    # an afterpulse repeats an old bit in a new slot: wrong about half of the time
    assert 0.03 < pooled(r) < 0.06


def test_afterpulses_lost_to_dead_time_are_not_counted():
    r = run_scenario(fast_cfg(**{"detector.afterpulse_prob": 0.1, "detector.afterpulse_tau_ns": 50.0,
                                 "detector.dead_time_ns": 100.0}))
    share = r.meta["afterpulses"] / r.meta["detector_clicks"]
    assert r.meta["afterpulses_lost"] > 0
    assert share < 0.09


def test_afterpulsing_shows_up_in_inter_click_intervals():
    # At 75 km clicks are rare (mean gap ~130 slots), so afterpulses ~6 slots after a click stand out.
    common = {"link.distance_km": 75.0, "detector.dead_time_ns": 1.0}
    clean = run_scenario(fast_cfg(**common))
    ap = run_scenario(fast_cfg(**common, **{"detector.afterpulse_prob": 0.1,
                                            "detector.afterpulse_tau_ns": 5.0}))
    assert mean(clean, "ici_short") < 0.15
    assert mean(ap, "ici_short") > mean(clean, "ici_short") + 0.05


def test_dead_time_is_exact_in_picoseconds():
    from qkd_bench import Link
    for ns in (1.0, 3.0, 10.0, 15.0, 30.0, 77.0):
        link = Link(fast_cfg(**{"detector.dead_time_ns": ns}))
        assert link.bob.qsdetector.detectors[0].dead_ps == round(ns * 1000)
