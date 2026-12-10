"""Command line: generate the benchmark data, write the scenario table, evaluate."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import scenarios as sc


def write_scenarios(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([sc.sparse(c) for c in sc.all_configs()], indent=1) + "\n")
    return path


def generate(out: str, jobs: int, sets=None) -> None:
    """Simulate every set of the table, or only `sets`."""
    from ..runner import run_many, save_results

    t0 = time.time()
    if sets:
        unknown = [s for s in sets if s not in sc.SETS]
        if unknown:
            raise SystemExit(f"unknown sets {unknown}; choose from {list(sc.SETS)}")
        configs = [c for s in sets for c in sc.set_configs(s)]
    else:
        configs = sc.all_configs()
    print(f"{len(configs)} runs, {sum(c.window.n_windows for c in configs)} windows", flush=True)
    results, failures = run_many(configs, jobs=jobs, out_dir=out)
    save_results(results, out, failures)
    (Path(out) / "generate_time.json").write_text(
        json.dumps({"wall_s": time.time() - t0, "jobs": jobs, "runs": len(configs), "sets": sets or list(sc.SETS)}))
    print(f"done in {time.time() - t0:.0f}s; failures: {[n for n, _ in failures]}")
    if failures:
        raise SystemExit(1)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m qkd_bench.benchmark", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="simulate every scenario of the table")
    g.add_argument("--out", required=True)
    g.add_argument("--jobs", type=int, default=8)
    g.add_argument("--sets", nargs="+", help="only these sets (default: all)")
    s = sub.add_parser("scenarios", help="write the scenario table as runner input")
    s.add_argument("--out", default="benchmark/scenarios_v1.json")
    e = sub.add_parser("evaluate", help="train, score and write the results")
    e.add_argument("--data", required=True, nargs="+", help="one or more data folders")
    e.add_argument("--out", required=True)
    e.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args(argv)
    if args.cmd == "generate":
        generate(args.out, args.jobs, args.sets)
    elif args.cmd == "scenarios":
        print(write_scenarios(args.out))
    else:
        from .evaluate import evaluate
        evaluate(args.data, args.out, jobs=args.jobs)


if __name__ == "__main__":
    main()
