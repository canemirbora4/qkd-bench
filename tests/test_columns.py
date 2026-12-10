"""ID_COLUMNS, FEATURE_COLUMNS and LABEL_COLUMNS cover windows.csv exactly."""

import pandas as pd

from conftest import fast_cfg
from qkd_bench import FEATURE_COLUMNS, ID_COLUMNS, LABEL_COLUMNS, run_scenario
from qkd_bench.runner import save_results

EVERYTHING = {
    "source.decoy_enabled": True, "detector.dark_count_rate": 1e4, "detector.afterpulse_prob": 0.02,
    "detector.dead_time_ns": 10.0, "drift.enabled": True, "drift.theta_sigma": 0.1,
    "raman.enabled": True, "intercept_resend.enabled": True, "jammer.enabled": True,
    "loss_attack.enabled": True, "faraday.enabled": True, "window.n_windows": 2,
}


def test_column_groups_cover_windows_table_exactly(tmp_path):
    result = run_scenario(fast_cfg(name="everything", **EVERYTHING))
    columns = list(pd.read_csv(save_results([result], tmp_path)).columns)
    groups = [set(ID_COLUMNS), set(FEATURE_COLUMNS), set(LABEL_COLUMNS)]
    assert sum(len(g) for g in groups) == len(set().union(*groups))       # disjoint
    assert len(ID_COLUMNS) + len(FEATURE_COLUMNS) + len(LABEL_COLUMNS) == len(columns)
    assert set().union(*groups) == set(columns)
    assert any(c.endswith("_r5") for c in FEATURE_COLUMNS)
