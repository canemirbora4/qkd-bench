# Changelog

## 0.2.1

- Benchmark: stealthy adaptive attacker sets S4b (aims under D0's calibrated alarm level,
  QBER about 0.048) and S4c (inside the honest spread, about 0.035). S4 is unchanged.
- `generate --sets` simulates selected sets; `evaluate --data` takes several data folders and
  rejects scenario names that appear in two of them.
- `attacked_qber.csv`: QBER of attacked windows in S4, S4b and S4c next to the honest windows.
- S0 to S4 results unchanged from 0.2.0.

## 0.2.0

- Detectors behind one interface (`qkd_bench.detectors`): QBER threshold, XGBoost on one window,
  temporal XGBoost (after Isha et al. 2026), LSTM (after Al-Kuwari et al. 2026), Isolation
  Forest (after Mohamed & Al-Kuwari 2026). Optional `ml` extra.
- Benchmark v1 (`qkd_bench.benchmark`): scenario table (`benchmark/scenarios_v1.json`), data
  generation, evaluation (AUC, TPR and realized FAR at a 1% FAR threshold, episode detection,
  per-attack TPR) and results in `benchmark_results/`.

## 0.1.1

- MIT license; SeQUeNCe notice in `THIRD_PARTY_NOTICES.md` and source comments on adapted code.
- README: modules, scenario format and dataset columns.
- `ID_COLUMNS`, `FEATURE_COLUMNS` and `LABEL_COLUMNS`, with a test that they cover `windows.csv`.
- Jammer calibration includes ticks where a jam click and a signal click coincide; exp8 re-run.
- Python 3.12 to 3.14 (SeQUeNCe 1.3.1's range); CI on Python 3.12 and 3.13.
- Speed line in `validation_results/notes.md` generated from `performance.csv`.

## 0.1.0

- First test bed on SeQUeNCe 1.3.1: decoy source, afterpulsing, polarization drift, Raman noise,
  intercept-resend, partial jamming, loss DoS and Faraday attacks (fixed, scheduled or adaptive),
  per-window telemetry, parallel runs to a dataset.
- Validation of every module against theory (`validation_results/`).
