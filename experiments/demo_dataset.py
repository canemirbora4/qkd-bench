"""Small end-to-end demo: generate a labelled dataset and score the QBER-threshold baseline.

    python experiments/demo_dataset.py --out data/demo --jobs 8

Scenarios cover every module: clean link, drift, Raman, afterpulsing, partial
and full intercept-resend, scheduled attacks, adaptive attackers that aim just
under the abort threshold, partial jamming, loss bursts and Faraday rotation. The last step scores the
standard 11% QBER abort rule, the baseline every ML detector must beat.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from qkd_bench import ScenarioConfig, updated
from qkd_bench.runner import run_many, save_results

BASE = {"window.n_windows": 20, "window.macro_dt_s": 10.0}
NOISY = {"drift.enabled": True, "drift.theta_sigma": 0.1, "drift.theta_tau_s": 120.0,
         "drift.phase_sigma": 0.12, "drift.phase_tau_s": 300.0,
         "drift.chi_sigma": 0.08, "drift.chi_tau_s": 200.0,
         "raman.enabled": True, "raman.power_mw_mean": 3.0}
PERIODIC = {"mode": "periodic", "period_s": 60.0, "duty": 0.5}


def sched(attack: str) -> dict:
    return {f"{attack}.schedule.{k}": v for k, v in PERIODIC.items()}


def scenarios(seed0: int = 100) -> list[ScenarioConfig]:
    specs = {
        "clean": {},
        "drift": {"drift.enabled": True, "drift.theta_sigma": 0.1, "drift.theta_tau_s": 120.0},
        "drift_raman": NOISY,
        "noisy_afterpulse": {**NOISY, "detector.afterpulse_prob": 0.06},
        "ir_full": {"intercept_resend.enabled": True, "intercept_resend.fraction": 1.0},
        "ir_20": {"intercept_resend.enabled": True, "intercept_resend.fraction": 0.2},
        "noisy_ir_periodic": {**NOISY, "intercept_resend.enabled": True,
                              "intercept_resend.fraction": 0.2, **sched("intercept_resend")},
        "noisy_ir_adaptive": {**NOISY, "intercept_resend.enabled": True,
                              "intercept_resend.policy": "cap", "intercept_resend.fraction": 1.0},
        "noisy_jam_periodic": {**NOISY, "jammer.enabled": True, "jammer.target_qber_increase": 0.03,
                               **sched("jammer")},
        "noisy_jam_adaptive": {**NOISY, "jammer.enabled": True, "jammer.policy": "cap",
                               "jammer.target_qber_increase": 0.2},
        "noisy_loss_periodic": {**NOISY, "loss_attack.enabled": True, "loss_attack.extra_loss_db": 3.0,
                                **sched("loss_attack")},
        "noisy_faraday_periodic": {**NOISY, "faraday.enabled": True, "faraday.rotation_rad": 0.2,
                                   **sched("faraday")},
        "short_link_noisy": {**NOISY, "link.distance_km": 20.0},
        "long_link_noisy": {**NOISY, "link.distance_km": 80.0, "window.pulses_per_batch": 200_000},
    }
    return [updated(ScenarioConfig(name=name, seed=seed0 + i), **BASE, **over)
            for i, (name, over) in enumerate(specs.items())]


def score_threshold(df: pd.DataFrame, threshold: float = 0.11) -> pd.DataFrame:
    alarm = df["qber"] > threshold
    out = []
    for name, g in df.groupby("scenario", sort=False):
        a = alarm[g.index]
        att = g["is_attack"].astype(bool)
        out.append({
            "scenario": name,
            "windows": len(g),
            "attack_windows": int(att.sum()),
            "mean_qber": g["qber"].mean(),
            "max_qber": g["qber"].max(),
            "detected": f"{int((a & att).sum())}/{int(att.sum())}" if att.any() else "-",
            "false_alarms": f"{int((a & ~att).sum())}/{int((~att).sum())}" if (~att).any() else "-",
        })
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/demo")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()

    results, failures = run_many(scenarios(), jobs=args.jobs, out_dir=args.out)
    path = save_results(results, args.out, failures)
    if failures:
        print(f"failed scenarios: {[n for n, _ in failures]}")
    df = pd.read_csv(path)
    print(f"\n{len(df)} windows saved to {path}\n")
    table = score_threshold(df)
    with pd.option_context("display.width", 140, "display.float_format", "{:.4f}".format):
        print("QBER > 11% abort rule (the baseline):")
        print(table.to_string(index=False))
    att = df["is_attack"].astype(bool)
    alarm = df["qber"] > 0.11
    print(f"\noverall: detection rate {np.mean(alarm[att]):.1%}, false alarm rate {np.mean(alarm[~att]):.1%}")
    (Path(args.out) / "baseline_threshold.csv").write_text(table.to_csv(index=False))


if __name__ == "__main__":
    main()
