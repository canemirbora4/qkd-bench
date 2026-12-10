"""Benchmark evaluation: metrics on hand-made examples, and no labels reach the detectors."""

import numpy as np
import pandas as pd
import pytest

from qkd_bench import FEATURE_COLUMNS, ID_COLUMNS
from qkd_bench.benchmark.evaluate import fit_and_score
from qkd_bench.benchmark.metrics import auc, episodes, rates, threshold_at_far, window_metrics
from qkd_bench.detectors import QberThreshold
from synthetic import synthetic_runs


def test_auc_on_hand_made_examples():
    assert auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == 0.75
    assert auc([0, 1], [0.5, 0.5]) == 0.5                      # ties count half
    assert auc([0, 0, 1], [1, 2, 3]) == 1.0
    assert np.isnan(auc([1, 1], [0.1, 0.2]))


def test_threshold_gives_one_percent_false_alarms():
    honest = np.arange(1, 1001, dtype=float)
    thr = threshold_at_far(honest, 0.01)
    assert abs(thr - 990.01) < 1e-9
    _, far = rates(np.zeros(1000), honest > thr)
    assert far == 0.01


def test_episode_detection_and_delay():
    runs = pd.DataFrame({"scenario": ["a"] * 8 + ["b"] * 4, "seed": [1] * 8 + [2] * 4,
                         "window": list(range(8)) + list(range(4)),
                         "is_attack": [0, 1, 1, 0, 1, 1, 1, 0] + [1, 1, 1, 1]})
    alarm = np.array([0, 0, 1, 0, 0, 0, 0, 1] + [1, 0, 0, 0], bool)   # alarm after an episode does not count
    n, detected, delays = episodes(runs.sample(frac=1, random_state=0).sort_index(), alarm)
    assert (n, detected, sorted(delays)) == (3, 2, [0, 1])
    m = window_metrics(runs.assign(attack="x"), alarm.astype(float), 0.5)
    assert m["episode_detection"] == 2 / 3 and m["median_delay"] == 0.5
    assert m["tpr"] == 2 / 9 and m["far"] == 1 / 3


class Spy(QberThreshold):
    """Records every column it is shown."""

    supervised = True
    seen: list = []

    def fit(self, X, y, X_val=None, y_val=None):
        Spy.seen.append(set(X.columns))
        Spy.seen.append(set(X_val.columns))
        self.y = y
        return super().fit(X, y, X_val, y_val)

    def score(self, X):
        Spy.seen.append(set(X.columns))
        return super().score(X)


def labelled(n_runs, prefix, seed):
    X, y = synthetic_runs(n_runs, 10, seed=seed, prefix=prefix)
    return X.assign(is_attack=y.astype(bool), attack=np.where(y == 1, "intercept_resend", "none"),
                    ir_active=y.astype(bool), ir_fraction=0.2 * y, drift_theta=0.1)


def test_no_label_column_reaches_the_detector():
    frames = {"T": labelled(4, "T__x__", 1), "V": labelled(2, "V__x__", 2), "S0": labelled(2, "S0__x__", 3)}
    Spy.seen = []
    det = Spy()
    scores = fit_and_score(det, frames)
    allowed = set(ID_COLUMNS) | set(FEATURE_COLUMNS)
    assert Spy.seen and all(cols <= allowed for cols in Spy.seen)
    assert np.array_equal(det.y, frames["T"]["is_attack"].astype(int).to_numpy())
    assert set(scores) == {"V", "S0"}


def test_one_class_detectors_see_only_honest_training_windows():
    frames = {"T": labelled(4, "T__x__", 1), "V": labelled(2, "V__x__", 2)}

    class OneClassSpy(Spy):
        supervised = False

    det = OneClassSpy()
    fit_and_score(det, frames)
    assert det.y.sum() == 0 and len(det.y) == int((~frames["T"]["is_attack"]).sum())


def test_evaluate_end_to_end_with_qber_threshold(tmp_path):
    pytest.importorskip("matplotlib")
    from qkd_bench.benchmark.evaluate import evaluate
    from qkd_bench.benchmark.scenarios import TEST_SETS
    parts = [labelled(4, "T__none__", 1), labelled(3, "V__none__", 2)]
    parts += [labelled(2, f"{s}__none__", 10 + i) for i, s in enumerate(TEST_SETS)]
    data = tmp_path / "data"
    data.mkdir()
    pd.concat(parts).to_csv(data / "windows.csv", index=False)
    evaluate(str(data), str(tmp_path / "out"), jobs=1, detectors=["qber_threshold"])
    res = pd.read_csv(tmp_path / "out" / "results.csv")
    assert set(res.test_set) == set(TEST_SETS)
    assert {"qber_threshold", "qber_threshold@0.11"} == set(res.detector)
    att = pd.read_csv(tmp_path / "out" / "attacked_qber.csv")
    assert set(att.test_set) == {"S4", "S4b", "S4c"} and "honest" in set(att.windows)
    for f in ("per_attack.csv", "natural_qber.csv", "meta.json", "notes.md", "figures/auc_heatmap.png",
              "figures/tpr_far.png"):
        assert (tmp_path / "out" / f).exists(), f


def test_duplicate_scenario_names_across_folders_raise(tmp_path):
    from qkd_bench.benchmark.evaluate import load
    for d, seed in (("a", 1), ("b", 2)):
        (tmp_path / d).mkdir()
        labelled(2, "S4b__none__", seed).to_csv(tmp_path / d / "windows.csv", index=False)
    with pytest.raises(ValueError, match="appears in both"):
        load([tmp_path / "a", tmp_path / "b"])
    frames = load([tmp_path / "a"])
    assert set(frames) == {"S4b"}
