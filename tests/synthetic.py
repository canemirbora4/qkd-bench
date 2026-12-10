"""Small synthetic window tables for detector tests (no simulation)."""

import numpy as np
import pandas as pd

from qkd_bench import FEATURE_COLUMNS, ID_COLUMNS


def synthetic_runs(n_runs: int = 8, n_windows: int = 15, seed: int = 0, prefix: str = "run"):
    """Runs with random features; attacked windows (second half of odd runs) have higher QBER.

    Returns (X with ID + feature columns, y = is_attack), rows shuffled.
    """
    rng = np.random.default_rng(seed)
    rows, ys = [], []
    for r in range(n_runs):
        for k in range(n_windows):
            attack = r % 2 == 1 and k >= n_windows // 2
            row = {c: rng.normal() for c in FEATURE_COLUMNS}
            row["qber"] = 0.02 + 0.005 * rng.normal() + (0.04 if attack else 0.0)
            row["qber_z"] = row["qber"] + 0.002 * rng.normal()
            row["y0"] = np.nan if rng.random() < 0.2 else row["y0"]       # some missing values
            row.update({"scenario": f"{prefix}{r}", "seed": 100 + r, "window": k, "macro_time_s": 10.0 * k})
            rows.append(row)
            ys.append(int(attack))
    X = pd.DataFrame(rows)[list(ID_COLUMNS) + list(FEATURE_COLUMNS)]
    perm = rng.permutation(len(X))
    return X.iloc[perm].reset_index(drop=True), np.asarray(ys)[perm]
