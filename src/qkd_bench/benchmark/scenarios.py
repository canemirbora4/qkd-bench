"""Benchmark v1 scenario table: one training set, one validation set, five test sets.

Every run has the same window size (pulses cannot reveal the scenario), decoys on and the
package's default detector (dark counts, dead time, afterpulsing). Attacks switch on and
off at random (mean on 60 s, mean off 90 s), so attack runs mix honest and attacked
windows. Scenario names are "<set>__<attack config>__<i>"; detectors never see them.
"""

from __future__ import annotations

from ..config import ScenarioConfig, updated

COMMON = {
    "window.pulses_per_batch": 100_000,
    "window.batches_per_window": 5,
    "window.n_windows": 40,
    "window.macro_dt_s": 10.0,
    "source.decoy_enabled": True,
}

# Drift (three OU angles, tau = 300 s) and Raman (co-propagating, physical model) levels.
# Tuned so that the mean honest QBER at 25 km is about 1%, 2-3% and 4-6%
# (measured values: benchmark_results/natural_qber.csv).
NOISE = {
    "low": {"drift.enabled": True, "drift.theta_sigma": 0.02, "drift.phase_sigma": 0.03,
            "drift.chi_sigma": 0.02, "raman.enabled": True, "raman.power_mw_mean": 1.0,
            "raman.jump_size": 0.15},
    "medium": {"drift.enabled": True, "drift.theta_offset": 0.09, "drift.theta_sigma": 0.045,
               "drift.phase_sigma": 0.08, "drift.chi_sigma": 0.045,
               "raman.enabled": True, "raman.power_mw_mean": 3.0, "raman.jump_size": 0.15},
    "high": {"drift.enabled": True, "drift.theta_offset": 0.15, "drift.theta_sigma": 0.025,
             "drift.phase_sigma": 0.08, "drift.chi_sigma": 0.04,
             "raman.enabled": True, "raman.power_mw_mean": 8.0, "raman.jump_size": 0.15},
}

RANDOM_SCHEDULE = {"mode": "random", "mean_on_s": 60.0, "mean_off_s": 90.0}


def _attack(section: str, **fields) -> dict:
    out = {f"{section}.enabled": True}
    out.update({f"{section}.{k}": v for k, v in fields.items()})
    out.update({f"{section}.schedule.{k}": v for k, v in RANDOM_SCHEDULE.items()})
    return out


A_TRAIN = {
    "none": {},
    "ir_0.1": _attack("intercept_resend", fraction=0.1),
    "ir_0.2": _attack("intercept_resend", fraction=0.2),
    "ir_0.3": _attack("intercept_resend", fraction=0.3),
    "jam_0.02": _attack("jammer", target_qber_increase=0.02),
    "jam_0.04": _attack("jammer", target_qber_increase=0.04),
}
A_UNSEEN = {
    "none": {},
    "loss_3db": _attack("loss_attack", extra_loss_db=3.0),
    "loss_6db": _attack("loss_attack", extra_loss_db=6.0),
    "faraday_0.15": _attack("faraday", rotation_rad=0.15),
    "faraday_0.25": _attack("faraday", rotation_rad=0.25),
}
A_ADAPT = {
    "none": {},
    "ir_cap": _attack("intercept_resend", policy="cap", fraction=1.0),
    "jam_cap": _attack("jammer", policy="cap", target_qber_increase=0.2),
    "ir_jam_cap": {**_attack("intercept_resend", policy="cap", fraction=1.0),
                   **_attack("jammer", policy="cap", target_qber_increase=0.2)},
}


def _adapt_with_cap(cap: float, margin: float) -> dict:
    """A_ADAPT with the cap policy aiming at QBER cap - margin on every attack."""
    out = {"none": {}}
    for name, over in A_ADAPT.items():
        if name == "none":
            continue
        out[name] = dict(over)
        for section in ("intercept_resend", "jammer"):
            if f"{section}.enabled" in over:
                out[name][f"{section}.qber_cap"] = cap
                out[name][f"{section}.margin"] = margin
    return out


# S4 aims under 11%, i.e. above the calibrated thresholds (D0's is about 0.058 in v1).
# S4b stays under D0's calibrated alarm level; S4c hides inside the honest spread.
A_ADAPT_S4B = _adapt_with_cap(0.058, 0.01)
A_ADAPT_S4C = _adapt_with_cap(0.045, 0.01)
ATTACK_SETS = {"A_train": A_TRAIN, "A_unseen": A_UNSEEN, "A_adapt": A_ADAPT,
               "A_adapt_s4b": A_ADAPT_S4B, "A_adapt_s4c": A_ADAPT_S4C}

# set -> (distance km, noise level, attack set, seeds per attack config, seed offset)
SETS = {
    "T": (25.0, "medium", "A_train", 10, 100_000),
    "V": (25.0, "medium", "A_train", 5, 200_000),
    "S0": (25.0, "medium", "A_train", 5, 300_000),
    "S1": (25.0, "high", "A_train", 5, 400_000),
    "S2a": (10.0, "medium", "A_train", 5, 500_000),
    "S2b": (50.0, "medium", "A_train", 5, 600_000),
    "S3": (25.0, "medium", "A_unseen", 5, 700_000),
    "S4": (25.0, "medium", "A_adapt", 5, 800_000),
    "S4b": (25.0, "medium", "A_adapt_s4b", 5, 1_000_000),
    "S4c": (25.0, "medium", "A_adapt_s4c", 5, 1_100_000),
    # honest runs at the low noise level, only for natural_qber.csv
    "C_low": (25.0, "low", "A_train", 5, 900_000),
}
TRAIN_SET, VAL_SET = "T", "V"
TEST_SETS = ("S0", "S1", "S2a", "S2b", "S3", "S4", "S4b", "S4c")
SEED_STRIDE = 1_000      # seed = offset + SEED_STRIDE * config index + i


def set_configs(set_name: str) -> list[ScenarioConfig]:
    km, noise, attack_set, n, offset = SETS[set_name]
    attacks = ATTACK_SETS[attack_set]
    if set_name == "C_low":
        attacks = {"none": {}}
    out = []
    for j, (attack, over) in enumerate(attacks.items()):
        for i in range(n):
            cfg = ScenarioConfig(name=f"{set_name}__{attack}__{i}", seed=offset + SEED_STRIDE * j + i)
            out.append(updated(cfg, **COMMON, **NOISE[noise], **{"link.distance_km": km}, **over))
    return out


def all_configs() -> list[ScenarioConfig]:
    return [c for s in SETS for c in set_configs(s)]


def set_of(scenario: str) -> str:
    return scenario.split("__", 1)[0]


def condition_of(set_name: str) -> str:
    km, noise, *_ = SETS[set_name]
    return f"{km:g} km, {noise} noise"


def sparse(cfg: ScenarioConfig) -> dict:
    """Only the fields that differ from the defaults (the runner fills in the rest)."""
    def diff(a, b):
        out = {}
        for k, v in a.items():
            if isinstance(v, dict):
                d = diff(v, b[k])
                if d:
                    out[k] = d
            elif v != b[k] or k in ("name", "seed"):
                out[k] = v
        return out
    return diff(cfg.to_dict(), ScenarioConfig().to_dict())
