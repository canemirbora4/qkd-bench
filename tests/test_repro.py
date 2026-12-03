"""Reproducibility, common random numbers, label schema, config validation, runner."""

import json

import numpy as np
import pandas as pd
import pytest

from conftest import fast_cfg
from qkd_bench import ScenarioConfig, run_scenario, updated
from qkd_bench.runner import run_many, save_results
from qkd_bench.simulation import LABEL_DEFAULTS

NOISY = {"drift.enabled": True, "drift.theta_sigma": 0.2, "drift.theta_tau_s": 5.0,
         "raman.enabled": True, "raman.rate_per_mw": 5e6}
# Everything random switched on: dark counts, afterpulses, dead time, decoys.
BUSY = {**NOISY, "detector.dark_count_rate": 1e5, "detector.afterpulse_prob": 0.05,
        "detector.dead_time_ns": 10.0, "source.decoy_enabled": True}
EVERY_OTHER = {"mode": "periodic", "period_s": 2.0, "duty": 0.5}


def test_same_seed_same_counts():
    a = run_scenario(fast_cfg(seed=5, **BUSY))
    b = run_scenario(fast_cfg(seed=5, **BUSY))
    assert np.array_equal(a.counts, b.counts)
    assert np.array_equal(a.ici, b.ici)


def test_different_seed_different_counts():
    a = run_scenario(fast_cfg(seed=5, **NOISY))
    b = run_scenario(fast_cfg(seed=6, **NOISY))
    assert not np.array_equal(a.counts, b.counts)


@pytest.mark.parametrize("attack", ["intercept_resend", "jammer", "loss_attack", "faraday"])
def test_attack_changes_only_the_windows_it_is_active_in(attack):
    """Common random numbers: with the attack on in windows 0, 2 and off in 1, 3, the off
    windows are bit-identical to the clean run, even with dark counts, afterpulses, dead
    time, decoys, drift and Raman all drawing random numbers."""
    clean = run_scenario(fast_cfg(seed=7, **BUSY))
    over = {f"{attack}.enabled": True, **{f"{attack}.schedule.{k}": v for k, v in EVERY_OTHER.items()}}
    attacked = run_scenario(fast_cfg(seed=7, **BUSY, **over))
    for k in (1, 3):
        assert np.array_equal(clean.counts[k], attacked.counts[k]), k
        assert np.array_equal(clean.ici[k], attacked.ici[k]), k
    assert not np.array_equal(clean.counts[0], attacked.counts[0])
    for key in ("drift_theta", "raman_power_mw"):
        assert [r[key] for r in clean.rows] == [r[key] for r in attacked.rows], key


def test_every_row_has_the_full_label_schema():
    clean = run_scenario(fast_cfg(**{"window.n_windows": 1}))
    for key, default in LABEL_DEFAULTS.items():
        assert clean.rows[0][key] == default, key
    assert clean.rows[0]["attack"] == "none" and clean.rows[0]["is_attack"] is False


def test_config_json_round_trip():
    cfg = fast_cfg(**NOISY, **{"jammer.enabled": True, "jammer.schedule.mode": "random"})
    assert ScenarioConfig.from_json(cfg.to_json()) == cfg
    np_seed = updated(cfg, seed=np.int64(3))
    assert ScenarioConfig.from_json(np_seed.to_json()).seed == 3


@pytest.mark.parametrize("path,value", [
    ("source.mu_vacuum", 0.05), ("source.mu_decoy", 0.6), ("source.p_vacuum", 0.0),
    ("detector.efficiency", 0.0), ("detector.afterpulse_prob", 1.0),
    ("intercept_resend.fraction", 1.5), ("intercept_resend.policy", "smart"),
    ("jammer.target_qber_increase", 0.45), ("window.n_windows", 0),
    ("link.classical_delay_ps", 0), ("drift.theta_tau_s", 0.0), ("raman.direction", "sideways"),
    ("intercept_resend.schedule.mode", "sometimes"),
])
def test_invalid_config_is_rejected(path, value):
    with pytest.raises(ValueError):
        fast_cfg(**{"source.decoy_enabled": True, path: value})


def test_bad_config_paths_are_rejected():
    with pytest.raises(KeyError):
        fast_cfg(**{"lnk.distance_km": 5})
    with pytest.raises(KeyError):
        fast_cfg(**{"seed.x": 5})


def test_run_many_saves_and_isolates_failures(tmp_path):
    cfgs = [fast_cfg(name="clean", seed=1, **{"window.n_windows": 2}),
            fast_cfg(name="ir", seed=2, **{"window.n_windows": 2, "intercept_resend.enabled": True}),
            # a jam target that needs a click probability >= 1 fails inside the worker
            fast_cfg(name="broken", seed=3, **{"window.n_windows": 2, "jammer.enabled": True,
                                               "jammer.target_qber_increase": 0.39,
                                               "link.distance_km": 1.0, "source.mu_signal": 0.8,
                                               "detector.efficiency": 1.0})]
    results, failures = run_many(cfgs, jobs=2, progress=False, out_dir=tmp_path)
    assert [r.config.name for r in results] == ["clean", "ir"]
    assert [n for n, _ in failures] == ["broken"]
    path = save_results(results, tmp_path, failures)
    df = pd.read_csv(path)
    assert len(df) == 4
    assert set(df["attack"]) == {"none", "intercept_resend"}
    assert df[list(LABEL_DEFAULTS)].notna().all().all()
    npz = np.load(tmp_path / "scenarios" / "ir.npz")
    assert npz["counts"].shape[0] == 2 and list(npz["mus"]) == [0.5]
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["versions"]["sequence"] == "1.3.1"
    assert meta["failures"][0]["scenario"] == "broken"
    assert not (tmp_path / "scenarios" / "broken.json").exists()
