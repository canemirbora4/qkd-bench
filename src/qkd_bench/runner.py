"""Run many scenarios in parallel and save the dataset.

Output directory layout:
    windows.csv              one row per window: features + ground-truth labels
    scenarios/<name>.json    the exact config of every scenario
    scenarios/<name>.npz     raw count tables, inter-click histograms, axis metadata
    meta.json                run metadata (versions, wall time, pulses, failures)

Each scenario is written as soon as it finishes, so a failing scenario does not
lose the others; failures are reported at the end and listed in meta.json.

Command line:
    python -m qkd_bench.runner scenarios.json --out data/run1 --jobs 8
where scenarios.json holds a list of ScenarioConfig dicts.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import platform
import re
import subprocess
import time
import traceback
from importlib import metadata
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from .config import ScenarioConfig
from .features import CLASS_NAMES
from .protocol import ICI_EDGES
from .simulation import ScenarioResult, run_scenario

_NAME_OK = re.compile(r"^[A-Za-z0-9_.+-]+$")


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def _clean(o):
    """Replace NaN/inf (invalid JSON) with None, recursively."""
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def dump_json(obj) -> str:
    return json.dumps(_clean(json.loads(json.dumps(obj, default=_json_default))), indent=2)


def _run_dict(cfg_dict: dict):
    """Worker: returns ("ok", result) or ("error", name, traceback)."""
    try:
        return "ok", run_scenario(ScenarioConfig.from_dict(cfg_dict))
    except Exception:
        return "error", cfg_dict.get("name", "?"), traceback.format_exc()


def _check_configs(configs: list[ScenarioConfig]) -> None:
    names = [c.name for c in configs]
    if len(set(names)) != len(names):
        raise ValueError("scenario names must be unique")
    bad = [n for n in names if not _NAME_OK.match(n)]
    if bad:
        raise ValueError(f"scenario names must be usable as file names: {bad}")


def save_scenario(res: ScenarioResult, out: Path) -> None:
    d = out / "scenarios"
    d.mkdir(parents=True, exist_ok=True)
    name = res.config.name
    (d / f"{name}.json").write_text(dump_json(res.config.to_dict()))
    n_classes = res.counts.shape[1]
    np.savez_compressed(
        d / f"{name}.npz", counts=res.counts, ici=res.ici,
        mus=np.asarray(res.config.source.intensities()[0]),
        class_names=np.asarray(CLASS_NAMES[:n_classes] if n_classes == 3 else ("signal",)),
        counts_axes=np.asarray(["window", "class", "alice_basis", "bob_basis", "alice_bit",
                                "outcome(0 none,1 D0,2 D1,3 double)"]),
        ici_edges_slots=ICI_EDGES[:-1])


def run_many(configs: Iterable[ScenarioConfig], jobs: int = 1, progress: bool = True,
             out_dir: Optional[str | Path] = None) -> tuple[list[ScenarioResult], list[tuple[str, str]]]:
    """Run scenarios, each in its own process (SeQUeNCe's BB84 uses global numpy state).

    Returns (results in input order, failures as (name, traceback)). With `out_dir`,
    each scenario's json/npz is written as soon as it finishes.
    """
    configs = list(configs)
    _check_configs(configs)
    names = [c.name for c in configs]
    out = Path(out_dir) if out_dir is not None else None
    ctx = mp.get_context("spawn")
    results, failures = [], []
    t0 = time.time()
    with ctx.Pool(processes=max(1, jobs), maxtasksperchild=1) as pool:
        for i, item in enumerate(pool.imap_unordered(_run_dict, [c.to_dict() for c in configs]), 1):
            if item[0] == "ok":
                res = item[1]
                results.append(res)
                if out is not None:
                    save_scenario(res, out)
                msg = f"{res.config.name}: {len(res.rows)} windows, {res.meta['wall_s']:.1f}s"
            else:
                failures.append((item[1], item[2]))
                msg = f"{item[1]}: FAILED ({item[2].strip().splitlines()[-1]})"
            if progress:
                print(f"[{i}/{len(configs)}] {msg} ({time.time() - t0:.0f}s total)", flush=True)
    order = {n: i for i, n in enumerate(names)}
    results.sort(key=lambda r: order[r.config.name])
    return results, failures


def _versions() -> dict:
    def ver(pkg):
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return "unknown"
    try:
        git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             cwd=Path(__file__).parent, timeout=5).stdout.strip() or None
    except Exception:
        git = None
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "sequence": ver("sequence"), "qkd_bench": ver("qkd-bench"), "git_commit": git}


def save_results(results: list[ScenarioResult], out_dir: str | Path,
                 failures: Optional[list[tuple[str, str]]] = None) -> Path:
    """Write windows.csv, meta.json and per-scenario files.

    Per-scenario files of names not in this run are removed, so the directory
    always describes exactly one run.
    """
    out = Path(out_dir)
    (out / "scenarios").mkdir(parents=True, exist_ok=True)
    keep = {r.config.name for r in results}
    for f in (out / "scenarios").glob("*"):
        if f.suffix in (".json", ".npz") and f.stem not in keep:
            f.unlink()
    rows = []
    for res in results:
        save_scenario(res, out)
        rows.extend(res.rows)
    pd.DataFrame(rows).to_csv(out / "windows.csv", index=False)
    meta = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "versions": _versions(),
        "scenarios": {r.config.name: {k: v for k, v in r.meta.items() if k != "bb84_error_rates"}
                      for r in results},
        "failures": [{"scenario": n, "traceback": tb} for n, tb in (failures or [])],
    }
    (out / "meta.json").write_text(dump_json(meta))
    return out / "windows.csv"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenarios", help="JSON file with a list of scenario configs")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--jobs", type=int, default=max(1, (mp.cpu_count() or 2) - 2))
    args = ap.parse_args(argv)
    configs = [ScenarioConfig.from_dict(d) for d in json.loads(Path(args.scenarios).read_text())]
    results, failures = run_many(configs, jobs=args.jobs, out_dir=args.out)
    path = save_results(results, args.out, failures)
    print(f"saved {sum(len(r.rows) for r in results)} windows to {path}")
    if failures:
        print(f"{len(failures)} scenario(s) failed: {[n for n, _ in failures]} (see meta.json)")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
