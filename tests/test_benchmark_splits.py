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


def test_stealthy_sets_differ_from_s4_only_in_the_cap():
    from dataclasses import replace
    s4 = {c.name.split("__", 1)[1]: c for c in sc.set_configs("S4")}
    for name, cap in (("S4b", 0.058), ("S4c", 0.045)):
        cfgs = sc.set_configs(name)
        assert len(cfgs) == 20 and name in sc.TEST_SETS
        for c in cfgs:
            ref = s4[c.name.split("__", 1)[1]]
            for section in ("intercept_resend", "jammer"):
                a, b = getattr(c, section), getattr(ref, section)
                if a.enabled:
                    assert (a.qber_cap, a.margin) == (cap, 0.01)
                assert replace(a, qber_cap=b.qber_cap, margin=b.margin) == b
            assert (c.link, c.drift, c.raman, c.window, c.detector, c.source) == \
                   (ref.link, ref.drift, ref.raman, ref.window, ref.detector, ref.source)
