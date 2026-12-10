"""Attacks: intercept-resend (A1), partial jamming (A2), loss DoS (A3), Faraday rotation (A4)."""

import numpy as np

from conftest import fast_cfg, mean, pooled, single_click_qber
from qkd_bench import run_scenario


def test_full_intercept_resend_gives_25_percent(baseline):
    r = run_scenario(fast_cfg(**{"intercept_resend.enabled": True, "intercept_resend.fraction": 1.0}))
    assert abs(pooled(r) - 0.25) < 0.01
    assert abs(pooled(r, "qber_z") - 0.25) < 0.015
    assert abs(pooled(r, "qber_x") - 0.25) < 0.015
    # Eve resends the same photon number, so the click rate does not change
    assert abs(mean(r, "click_rate") / mean(baseline, "click_rate") - 1) < 0.03
    assert all(row["attack"] == "intercept_resend" for row in r.rows)


def test_partial_intercept_resend_is_quarter_of_fraction():
    r = run_scenario(fast_cfg(**{"intercept_resend.enabled": True, "intercept_resend.fraction": 0.2}))
    assert abs(pooled(r) - 0.05) < 0.007
    assert abs(mean(r, "ir_attacked_share") - 0.2) < 0.01
    # unlike drift, intercept-resend leaves no correlation in discarded rounds
    assert abs(mean(r, "corr_zx")) < 0.05
    assert abs(mean(r, "corr_xz")) < 0.05


def test_scheduled_attack_labels_and_effect():
    r = run_scenario(fast_cfg(**{
        "intercept_resend.enabled": True, "intercept_resend.fraction": 0.4,
        "intercept_resend.schedule.mode": "periodic", "intercept_resend.schedule.period_s": 2.0,
        "intercept_resend.schedule.duty": 0.5, "window.macro_dt_s": 1.0, "window.n_windows": 6}))
    assert [row["ir_active"] for row in r.rows] == [True, False] * 3
    assert [row["ir_scheduled"] for row in r.rows] == [True, False] * 3
    for row in r.rows:
        if row["ir_active"]:
            assert abs(row["qber"] - 0.10) < 0.02
        else:
            assert row["qber"] < 0.005


def test_jammer_hits_target_qber_increase(baseline):
    target = 0.03
    r = run_scenario(fast_cfg(**{"jammer.enabled": True, "jammer.target_qber_increase": target}))
    assert abs(pooled(r) - target) < 0.004            # ~3 sigma with ~15k sifted bits
    assert mean(r, "click_rate") > mean(baseline, "click_rate")
    assert all(row["attack"] == "jamming" and row["jam_injected"] > 0 for row in r.rows)


def test_jammer_calibration_inverts_the_coincidence_model():
    from qkd_bench.attacks import jam_click_prob, jammed_qber_increase
    for p_s in (1e-4, 0.01, 0.076, 0.3):
        for e0 in (0.0, 0.02, 0.1):
            for d in (0.005, 0.03, 0.1, 0.25):
                p_n = jam_click_prob(d, p_s, e0)
                assert abs(jammed_qber_increase(p_n, p_s, e0) - d) < 1e-9, (p_s, e0, d)
    # e0 = 0 and p_s -> 0 give back the old formula d p_s / (1/2 - d)
    assert abs(jam_click_prob(0.03, 1e-9) / (0.03 * 1e-9 / 0.47) - 1) < 1e-6


def test_jammer_calibration_holds_on_default_link():
    # 50 km, decoys, dead time, afterpulsing, dark counts: increase vs the same seed without jamming
    common = {"window.n_windows": 3, "window.pulses_per_batch": 100_000}
    from qkd_bench import ScenarioConfig, updated
    base = run_scenario(updated(ScenarioConfig(name="b", seed=4), **common))
    jam = run_scenario(updated(ScenarioConfig(name="j", seed=4), **common,
                               **{"jammer.enabled": True, "jammer.target_qber_increase": 0.04}))
    e0 = pooled(base)
    assert abs((pooled(jam) - e0) - 0.04 * (1 - 2 * e0)) < 0.008


def test_adaptive_intercept_resend_uses_previous_window_and_stays_under_cap():
    cap, margin, theta = 0.08, 0.01, 0.15              # drift alone gives ~2.1 % QBER
    r = run_scenario(fast_cfg(**{
        "drift.enabled": True, "drift.theta_offset": theta,
        "intercept_resend.enabled": True, "intercept_resend.policy": "cap",
        "intercept_resend.fraction": 1.0, "intercept_resend.qber_cap": cap,
        "intercept_resend.margin": margin, "window.n_windows": 6}))
    f = np.array([row["ir_fraction"] for row in r.rows])
    q = np.array([row["qber"] for row in r.rows])
    info = [row["ir_info_window"] for row in r.rows]
    assert f[0] == 0.0 and info[0] == -1               # nothing public before window 0
    assert info[1:] == [0, 1, 2, 3, 4]                 # the gap makes window k-1 public in time
    e = single_click_qber(np.sin(theta) ** 2)
    expected_f = (cap - margin - e) / (0.25 - e / 2)
    assert np.all(np.abs(f[1:] - expected_f) < 0.05), f
    # aims at cap - margin = 0.07; per-window statistical noise is ~0.003
    assert np.all(q[1:] < cap + 0.003), q
    assert abs(q[1:].mean() - (cap - margin)) < 0.005, q


def test_tiny_adaptive_fraction_is_not_labelled_an_attack():
    # natural QBER already above cap - margin: Eve has no room, so no attack and no label
    r = run_scenario(fast_cfg(**{
        "drift.enabled": True, "drift.theta_offset": 0.30,              # ~8.4 % natural QBER
        "intercept_resend.enabled": True, "intercept_resend.policy": "cap",
        "intercept_resend.qber_cap": 0.08, "intercept_resend.margin": 0.01}))
    assert all(row["ir_fraction"] == 0.0 for row in r.rows)
    assert all(row["attack"] == "none" for row in r.rows)
    assert all(row["ir_scheduled"] for row in r.rows)


def test_adaptive_jammer_stays_under_cap():
    cap, margin = 0.08, 0.01
    r = run_scenario(fast_cfg(**{
        "drift.enabled": True, "drift.theta_offset": 0.15,
        "jammer.enabled": True, "jammer.policy": "cap", "jammer.target_qber_increase": 0.3,
        "jammer.qber_cap": cap, "jammer.margin": margin, "window.n_windows": 6}))
    q = np.array([row["qber"] for row in r.rows])
    d = np.array([row["jam_target_increase"] for row in r.rows])
    assert d[0] == 0 and np.all(d[1:] > 0.03)
    assert np.all(q[1:] < cap + 0.006), q
    assert np.all(q[1:] > cap - margin - 0.015), q


def test_combined_adaptive_attacks_share_the_budget():
    cap, margin = 0.08, 0.01
    r = run_scenario(fast_cfg(**{
        "drift.enabled": True, "drift.theta_offset": 0.15,
        "intercept_resend.enabled": True, "intercept_resend.policy": "cap",
        "intercept_resend.fraction": 0.1, "intercept_resend.qber_cap": cap,
        "intercept_resend.margin": margin,
        "jammer.enabled": True, "jammer.policy": "cap", "jammer.target_qber_increase": 0.3,
        "jammer.qber_cap": cap, "jammer.margin": margin, "window.n_windows": 8}))
    q = np.array([row["qber"] for row in r.rows])
    assert np.all(q < cap + 0.006), q                  # no overshoot from double counting the room
    assert all(row["attack"] == "intercept_resend+jamming" for row in r.rows[1:])


def test_jammer_rejects_impossible_targets():
    from qkd_bench import Link
    link = Link(fast_cfg(**{"jammer.enabled": True}))
    try:
        link.jammer.rate_for_increase(0.499, e0=0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_loss_attack_drops_clicks_but_not_qber(baseline):
    r = run_scenario(fast_cfg(**{"loss_attack.enabled": True, "loss_attack.extra_loss_db": 3.0,
                                 "loss_attack.schedule.mode": "always"}))
    expected = 1 - np.exp(-0.5 * 10 ** (-0.2 * 25 / 10) * 10 ** (-0.3) * 0.5)
    assert abs(mean(r, "click_rate") / expected - 1) < 0.04
    assert pooled(r) == 0.0
    assert all(row["attack"] == "loss" for row in r.rows)


def test_faraday_rotation_raises_qber_in_both_bases_with_correlation():
    rot = 0.2
    r = run_scenario(fast_cfg(**{"faraday.enabled": True, "faraday.rotation_rad": rot,
                                 "faraday.schedule.mode": "always"}))
    expected = single_click_qber(np.sin(rot) ** 2)
    assert abs(pooled(r, "qber_z") - expected) < 0.006
    assert abs(pooled(r, "qber_x") - expected) < 0.006
    assert mean(r, "corr_zx") > 0.3
    assert all(row["attack"] == "faraday" for row in r.rows)
