"""Benchmark scenario table: disjoint seeds and runs between sets, same window size everywhere."""

import json

from qkd_bench import ScenarioConfig
from qkd_bench.benchmark import scenarios as sc


def test_sets_use_disjoint_seeds_and_runs():
    seeds, runs = {}, {}
    for name in sc.SETS:
        cfgs = sc.set_configs(name)
        seeds[name] = {c.seed for c in cfgs}
        runs[name] = {(c.name, c.seed) for c in cfgs}
        assert all(sc.set_of(c.name) == name for c in cfgs)
    names = list(sc.SETS)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not seeds[a] & seeds[b], (a, b)
            assert not runs[a] & runs[b], (a, b)


def test_every_run_has_the_same_window_size():
    sizes = {(c.window.pulses_per_batch, c.window.batches_per_window, c.window.n_windows)
             for c in sc.all_configs()}
    assert sizes == {(100_000, 5, 40)}


def test_committed_scenario_table_matches_code():
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "benchmark" / "scenarios_v1.json"
    stored = [ScenarioConfig.from_dict(d) for d in json.loads(path.read_text())]
    assert stored == sc.all_configs()
