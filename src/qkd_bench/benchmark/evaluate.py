"""Train every detector once on T (early stopping on V), calibrate a 1% FAR threshold on V's
honest windows, and score the test sets S0-S4 with the same model and threshold."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import platform
import subprocess
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from ..columns import FEATURE_COLUMNS, ID_COLUMNS
from . import scenarios as sc
from .metrics import TARGET_FAR, per_attack_tpr, threshold_at_far, window_metrics

DETECTOR_IDS = {"qber_threshold": "D0", "xgb_window": "D1", "xgb_temporal": "D2", "lstm": "D3",
                "iforest": "D4"}
MODEL_SEEDS = (0, 1, 2)
FIXED_RULE = "qber_threshold@0.11"
METRICS = ("auc", "tpr", "far", "episode_detection", "median_delay", "threshold")


def _dirs(data_dirs) -> list[Path]:
    if isinstance(data_dirs, (str, Path)):
        data_dirs = [data_dirs]
    return [Path(d) for d in data_dirs]


def read_windows(data_dirs) -> pd.DataFrame:
    """Concatenate windows.csv of one or more data folders; a scenario may appear in one folder only."""
    parts, seen = [], {}
    for d in _dirs(data_dirs):
        part = pd.read_csv(d / "windows.csv")
        for name in part["scenario"].unique():
            if name in seen:
                raise ValueError(f"scenario {name!r} appears in both {seen[name]} and {d}")
            seen[name] = d
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def load(data_dirs) -> dict[str, pd.DataFrame]:
    df = read_windows(data_dirs)
    df["set"] = df["scenario"].map(sc.set_of)
    return {name: g.drop(columns="set").reset_index(drop=True) for name, g in df.groupby("set")}


def split_xy(frame: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Detector input (ID and feature columns only) and is_attack."""
    cols = [c for c in list(ID_COLUMNS) + list(FEATURE_COLUMNS) if c in frame.columns]
    return frame[cols], frame["is_attack"].to_numpy(bool).astype(int)


def fit_and_score(det, frames: dict[str, pd.DataFrame], train: str = sc.TRAIN_SET,
                  val: str = sc.VAL_SET, score_sets=None) -> dict[str, np.ndarray]:
    """Fit on `train` (honest windows only for one-class detectors), early-stop on `val`,
    and return the scores of every other set. Only ID and feature columns reach the detector."""
    X, y = split_xy(frames[train])
    Xv, yv = split_xy(frames[val])
    if not det.supervised:
        keep = y == 0
        X, y = X[keep], y[keep]
    det.fit(X, y, Xv, yv)
    names = score_sets if score_sets is not None else [n for n in frames if n != train]
    return {n: det.score(split_xy(frames[n])[0]) for n in names}


def test_sets(frames) -> list[str]:
    """The test sets present in the data, in table order."""
    return [t for t in sc.TEST_SETS if t in frames]


def _job(args):
    name, seed, data_dir = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from ..detectors import make

    frames = load(data_dir)
    t0 = time.time()
    det = make(name, seed)
    scores = fit_and_score(det, frames, score_sets=[sc.VAL_SET, *test_sets(frames)])
    extra = {"epochs": getattr(det, "epochs_run", None)}
    if hasattr(det, "model") and hasattr(det.model, "best_iteration"):
        try:
            extra["best_iteration"] = int(det.model.best_iteration)
        except Exception:
            pass
    return name, seed, scores, time.time() - t0, extra


def _summary(values: list[float]) -> tuple[float, float]:
    a = np.asarray(values, float)
    if np.all(np.isnan(a)):
        return float("nan"), float("nan")
    return float(np.nanmean(a)), float(np.nanstd(a)) if len(a) > 1 else 0.0


def evaluate(data_dir, out_dir: str, jobs: int = 8, detectors=None) -> None:
    """data_dir: one data folder or a list of folders (their windows.csv are concatenated)."""
    data_dir = [str(d) for d in _dirs(data_dir)]
    t_start = time.time()
    out = Path(out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    frames = load(data_dir)
    names = list(detectors or DETECTOR_IDS)
    tasks = [(n, s, data_dir) for n in names for s in ((0,) if n == "qber_threshold" else MODEL_SEEDS)]
    tasks.sort(key=lambda t: t[0] != "lstm")         # slowest first
    results = []
    with mp.get_context("spawn").Pool(min(jobs, len(tasks)), maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_job, tasks):
            results.append(r)
            print(f"{r[0]} seed {r[1]}: {r[3]:.0f}s", flush=True)
    results.sort(key=lambda r: (names.index(r[0]), r[1]))

    v_honest = frames[sc.VAL_SET]["is_attack"].to_numpy(bool) == 0
    rows, attack_rows, timing = [], [], []
    for name, seed, scores, fit_s, extra in results:
        timing.append({"detector": name, "seed": seed, "fit_and_score_s": fit_s, **extra})
        variants = [(name, threshold_at_far(scores[sc.VAL_SET][v_honest]))]
        if name == "qber_threshold":
            variants.append((FIXED_RULE, 0.11))
        for label, thr in variants:
            for ts in test_sets(frames):
                m = window_metrics(frames[ts], scores[ts], thr)
                rows.append({"detector": label, "seed": seed, "test_set": ts, **m})
                for attack, (n, tpr) in per_attack_tpr(frames[ts], scores[ts], thr).items():
                    attack_rows.append({"detector": label, "seed": seed, "test_set": ts, "attack": attack,
                                        "n_windows": n, "tpr": tpr})
    raw = pd.DataFrame(rows)
    long = []
    for (det, ts), g in raw.groupby(["detector", "test_set"], sort=False):
        for metric in METRICS:
            mean, std = _summary(g[metric].tolist())
            long.append({"detector": det, "test_set": ts, "metric": metric, "mean": mean, "std": std,
                         "n_seeds": len(g)})
    results_df = pd.DataFrame(long)
    results_df.to_csv(out / "results.csv", index=False)
    pa = pd.DataFrame(attack_rows).groupby(["detector", "test_set", "attack"], sort=False).agg(
        n_windows=("n_windows", "first"), tpr_mean=("tpr", "mean"), tpr_std=("tpr", "std")).reset_index()
    pa["tpr_std"] = pa["tpr_std"].fillna(0.0)
    pa.to_csv(out / "per_attack.csv", index=False)
    natural = natural_qber(data_dir)
    natural.to_csv(out / "natural_qber.csv", index=False)
    d0_thr = threshold_at_far(frames[sc.VAL_SET].loc[v_honest, "qber"].to_numpy())
    attacked = attacked_qber(frames, d0_thr)
    attacked.to_csv(out / "attacked_qber.csv", index=False)

    figures(results_df, out / "figures")
    eval_s = time.time() - t_start
    write_meta(out, data_dir, timing, eval_s)
    write_notes(out, results_df, pa, natural)
    print(f"evaluation done in {eval_s:.0f}s")


ADAPTIVE_SETS = ("S4", "S4b", "S4c")


def attacked_qber(frames: dict[str, pd.DataFrame], d0_threshold: float) -> pd.DataFrame:
    """QBER of attacked windows per adaptive set and attack label, next to that set's honest windows,
    with the share above D0's V-calibrated threshold."""
    rows = []
    for ts in [t for t in ADAPTIVE_SETS if t in frames]:
        f = frames[ts]
        att = f["is_attack"].to_numpy(bool)
        groups = [("honest", ~att)] + [(a, att & (f["attack"].to_numpy() == a))
                                       for a in sorted(set(f.loc[att, "attack"]))]
        for label, m in groups:
            q = f.loc[m, "qber"]
            rows.append({"test_set": ts, "windows": label, "n_windows": int(m.sum()), "mean_qber": q.mean(),
                         "p95_qber": q.quantile(0.95), "max_qber": q.max(),
                         "share_above_d0_threshold": float((q > d0_threshold).mean()),
                         "d0_threshold": d0_threshold})
    return pd.DataFrame(rows)


def natural_qber(data_dir) -> pd.DataFrame:
    """Honest-window QBER per condition (distance and noise level)."""
    df = read_windows(data_dir)
    df = df[~df["is_attack"].astype(bool)].copy()
    df["set"] = df["scenario"].map(sc.set_of)
    df["condition"] = df["set"].map(sc.condition_of)
    rows = []
    for cond, g in df.groupby("condition"):
        sets = sorted(g["set"].unique(), key=list(sc.SETS).index)
        q = g["qber"]
        rows.append({"condition": cond, "sets": " ".join(sets), "honest_windows": len(g),
                     "mean": q.mean(), "p95": q.quantile(0.95), "max": q.max()})
    order = ["25 km, low noise", "25 km, medium noise", "25 km, high noise", "10 km, medium noise",
             "50 km, medium noise"]
    return pd.DataFrame(rows).set_index("condition").loc[[o for o in order if o in {r["condition"] for r in rows}]] \
        .reset_index()


def _pivot(results_df: pd.DataFrame, metric: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    r = results_df[results_df.metric == metric]
    mean = r.pivot(index="detector", columns="test_set", values="mean")
    std = r.pivot(index="detector", columns="test_set", values="std")
    order = [d for d in [*DETECTOR_IDS, FIXED_RULE] if d in mean.index]
    cols = [t for t in sc.TEST_SETS if t in mean.columns]
    return mean.loc[order, cols], std.loc[order, cols]


def _label(det: str) -> str:
    if det == FIXED_RULE:
        return "D0 qber > 0.11"
    return f"{DETECTOR_IDS.get(det, '?')} {det}"


def figures(results_df: pd.DataFrame, fig_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mean, _ = _pivot(results_df, "auc")
    mean = mean.drop(index=FIXED_RULE, errors="ignore")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    im = ax.imshow(mean.to_numpy(), cmap="viridis", vmin=0.3, vmax=1.0, aspect="auto")
    ax.set_xticks(range(mean.shape[1]), mean.columns)
    ax.set_yticks(range(mean.shape[0]), [_label(d) for d in mean.index])
    for i in range(mean.shape[0]):
        for j in range(mean.shape[1]):
            v = mean.iat[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", color="white" if v < 0.75 else "black", fontsize=10)
    ax.set_title("AUC by test set (mean over model seeds)")
    fig.colorbar(im, ax=ax, label="AUC")
    fig.tight_layout()
    fig.savefig(fig_dir / "auc_heatmap.png", dpi=160)
    plt.close(fig)

    tpr, tpr_sd = _pivot(results_df, "tpr")
    far, far_sd = _pivot(results_df, "far")
    dets = list(tpr.index)
    sets = list(tpr.columns)
    x = np.arange(len(sets))
    w = 0.8 / len(dets)
    colors = plt.get_cmap("tab10")
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for k, d in enumerate(dets):
        off = (k - (len(dets) - 1) / 2) * w
        axes[0].bar(x + off, tpr.loc[d], w, yerr=tpr_sd.loc[d], color=colors(k), label=_label(d), capsize=2)
        axes[1].bar(x + off, far.loc[d], w, yerr=far_sd.loc[d], color=colors(k), capsize=2)
    axes[0].set_ylabel("TPR (attacked windows)")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Detection rate and realized false alarm rate (threshold: 1% FAR on V)", pad=8)
    axes[1].axhline(TARGET_FAR, color="black", ls="--", lw=1, label="target FAR 1%")
    axes[1].set_ylabel("FAR (honest windows)")
    axes[1].set_yscale("symlog", linthresh=0.01)
    axes[1].set_ylim(0, 1.3)
    axes[1].set_xticks(x, sets)
    axes[1].legend(loc="upper left", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(dets), fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 0.995),
               frameon=False)
    for ax in axes:
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(fig_dir / "tpr_far.png", dpi=160)
    plt.close(fig)


def _versions() -> dict:
    def ver(p):
        try:
            return metadata.version(p)
        except metadata.PackageNotFoundError:
            return None
    return {p: ver(p) for p in ("qkd-bench", "sequence", "numpy", "pandas", "scikit-learn", "xgboost",
                                "torch", "matplotlib")} | {"python": platform.python_version()}


def _cpu() -> str:
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                              timeout=5).stdout.strip() or platform.processor()
    except Exception:
        return platform.processor()


def _git() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              timeout=5).stdout.strip() or None
    except Exception:
        return None


def write_meta(out: Path, data_dir, timing: list[dict], eval_s: float) -> None:
    gen = {}
    for d in _dirs(data_dir):
        f = d / "generate_time.json"
        gen[d.name] = json.loads(f.read_text()) if f.exists() else None
    meta = {
        "versions": _versions(),
        "git_head_at_evaluation": _git(),
        "cpu": _cpu(),
        "cpu_count": os.cpu_count(),
        "sets": {k: {"distance_km": v[0], "noise": v[1], "attacks": v[2], "seeds_per_config": v[3],
                     "seed_offset": v[4]} for k, v in sc.SETS.items()},
        "seed_rule": f"seed = offset + {sc.SEED_STRIDE} * attack_config_index + i",
        "model_seeds": list(MODEL_SEEDS),
        "target_far": TARGET_FAR,
        "generation": gen,
        "evaluation_wall_s": eval_s,
        "fit_and_score_s": timing,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=float) + "\n")


def _fmt(m: float, s: float, digits: int = 3, sign: bool = False) -> str:
    if np.isnan(m):
        return "n/a"
    v = f"{m:+.{digits}f}" if sign else f"{m:.{digits}f}"
    return f"{v} ± {s:.{digits}f}" if s > 0 else v


def _md(mean: pd.DataFrame, std: pd.DataFrame, digits: int = 3, sign: bool = False) -> str:
    cols = list(mean.columns)
    lines = ["| detector | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for d in mean.index:
        cells = [_fmt(mean.at[d, c], std.at[d, c], digits, sign) for c in cols]
        lines.append(f"| {_label(d)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_notes(out: Path, results_df: pd.DataFrame, pa: pd.DataFrame, natural: pd.DataFrame) -> None:
    from .notes import NOTES

    auc_m, auc_s = _pivot(results_df, "auc")
    auc_m, auc_s = auc_m.drop(index=FIXED_RULE), auc_s.drop(index=FIXED_RULE)
    tpr_m, tpr_s = _pivot(results_df, "tpr")
    far_m, far_s = _pivot(results_df, "far")
    drop = auc_m.sub(auc_m["S0"], axis=0).drop(columns="S0")
    nat = ["| condition | sets | honest windows | mean | p95 | max |", "|---|---|---|---|---|---|"]
    for r in natural.itertuples():
        nat.append(f"| {r.condition} | {r.sets} | {r.honest_windows} | {r.mean:.4f} | {r.p95:.4f} | {r.max:.4f} |")
    text = NOTES.format(
        natural="\n".join(nat),
        auc=_md(auc_m, auc_s), tpr=_md(tpr_m, tpr_s), far=_md(far_m, far_s),
        drop=_md(drop, drop * 0, sign=True),
    )
    (out / "notes.md").write_text(text)
