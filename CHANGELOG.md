# Changelog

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
