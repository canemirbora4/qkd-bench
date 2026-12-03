"""Step 1: the plain link, the timing fix, and the logger against SeQUeNCe's own numbers."""

import numpy as np
from sequence.kernel.timeline import Timeline
from sequence.topology.node import QKDNode

from conftest import P_CLICK_FAST, fast_cfg, mean, pooled
from qkd_bench import Link, run_scenario


def test_ideal_link_has_zero_qber_over_many_batches():
    # 800 short batches. Unpatched SeQUeNCe drifts 1 ps per batch and reaches ~50% QBER here.
    r = run_scenario(fast_cfg(**{"window.pulses_per_batch": 1000, "window.batches_per_window": 200}))
    assert all(row["qber"] == 0.0 for row in r.rows)
    assert r.meta["logged_batches"] == 800
    assert r.meta["out_of_window_batches"] == 0


def test_click_rate_matches_theory(baseline):
    assert abs(mean(baseline, "click_rate") / P_CLICK_FAST - 1) < 0.03


def test_sifting_keeps_half_of_clicks(baseline):
    for row in baseline.rows:
        assert abs(row["sifted_bits"] / row["clicks"] - 0.5) < 0.03


def test_no_errors_and_no_discarded_correlation_on_clean_link(baseline):
    assert pooled(baseline) == 0.0
    assert abs(mean(baseline, "corr_zx")) < 0.05
    assert abs(mean(baseline, "corr_xz")) < 0.05


def test_logger_agrees_exactly_with_sequence_bb84():
    # Dark counts, afterpulses and drift so that there is something to disagree about.
    r = run_scenario(fast_cfg(**{"drift.enabled": True, "drift.theta_offset": 0.25,
                                 "detector.dark_count_rate": 1e5, "detector.afterpulse_prob": 0.05,
                                 "detector.dead_time_ns": 10.0}))
    sifted = sum(row["sifted_bits"] for row in r.rows)
    errors = sum(round(row["qber"] * row["sifted_bits"]) for row in r.rows)
    keylen = r.config.bb84_keylen
    rates = r.meta["bb84_error_rates"]
    bb84_errors = round(sum(rates) * keylen)
    leftover = r.meta["bb84_key_bits"] - len(rates) * keylen
    # SeQUeNCe's BB84 sifted exactly the bits we counted...
    assert r.meta["bb84_key_bits"] == sifted
    # ...and its keys (all but the last partial one) hold a subset of our errors.
    assert bb84_errors <= errors <= bb84_errors + leftover


def test_get_bits_matches_sequence_qkdnode():
    """Our get_bits gives SeQUeNCe's bits for any click pattern with at most one click per
    detector per slot (the only case where they differ is documented in get_bits)."""
    link = Link(fast_cfg())
    ours = link.bob
    tl = Timeline()
    ref = QKDNode("ref", tl, stack_size=0)
    rng = np.random.default_rng(0)
    freq, n, start = 1e9, 2000, 7_000_000
    for _ in range(20):
        times = []
        for d in range(2):
            slots = np.flatnonzero(rng.random(n) < 0.05)
            jitter = rng.integers(-300, 300, size=len(slots))
            times.append((start + slots * 1000 + jitter).tolist())
        for node in (ours, ref):
            node.components[node.name + ".qsdetector"].trigger_times = [list(times[0]), list(times[1])]
        ours.reset_click_state()
        a = ours.get_bits(n / freq, start, freq, "bob.qsdetector")
        b = ref.get_bits(n / freq, start, freq, "ref.qsdetector")
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_dead_time_lowers_click_rate(baseline):
    r = run_scenario(fast_cfg(**{"detector.dead_time_ns": 100.0}))
    # each detector clicks on ~3.8% of slots; non-paralyzable dead time of 100 slots
    rate = P_CLICK_FAST / 2
    expected = 2 * rate / (1 + rate * 100)
    assert abs(mean(r, "click_rate") / expected - 1) < 0.05
    assert pooled(r) == 0.0


def test_windows_are_separated_by_a_gap_long_enough_for_disclosure():
    link = Link(fast_cfg())
    c = link.clock
    assert c.gap_ps >= link.qdelay + 3 * link.cdelay
    assert c.window_start(1) - c.window_start(0) == c.window_ps + c.gap_ps
