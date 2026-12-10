# Benchmark v1: detectors under changing conditions

## Setup

- Simulator: qkd-bench on SeQUeNCe 1.3.1, decoy-state BB84 (0.5 / 0.1 / 0), default detector
  (efficiency 0.25, dark counts 1e3 /s, dead time 10 ns, afterpulsing 2%).
- Every run: 40 windows of 500,000 pulses, 10 s apart. Attacks switch on and off at random
  (mean on 60 s, mean off 90 s), so attack runs mix honest and attacked windows.
- Train T: 25 km, medium noise, attacks none / intercept-resend 0.1, 0.2, 0.3 / jamming
  +0.02, +0.04, 10 seeds each. Validation V and S0: same conditions, 5 seeds each.
- Test sets: S1 high noise; S2a 10 km; S2b 50 km; S3 unseen attacks (loss DoS 3 and 6 dB,
  Faraday 0.15 and 0.25 rad); S4 adaptive attackers (intercept-resend, jamming and both, each
  aiming just under QBER 0.11, i.e. above the calibrated thresholds). S4b and S4c: the same
  attackers, conditions and schedules, but aiming under QBER 0.058 - 0.01 = 0.048 (just under
  D0's calibrated alarm level 0.0579) and 0.045 - 0.01 = 0.035 (inside the honest spread,
  honest p95 about 0.043). All sets use disjoint seeds (offsets in `meta.json`).
- Each detector is trained once on T (early stopping on V). Alarm threshold: 99th percentile
  of its scores on V's honest windows (target false alarm rate 1%), kept fixed for every test
  set. D1 to D4 are trained with model seeds 0, 1, 2; values are mean ± std over those seeds.
- Detectors see only `ID_COLUMNS` and `FEATURE_COLUMNS`; `scenario` and `seed` are used only to
  group windows into runs; scores for window k use windows 0..k only (tested).

Honest QBER per condition (`natural_qber.csv`):

| condition | sets | honest windows | mean | p95 | max |
|---|---|---|---|---|---|
| 25 km, low noise | C_low | 200 | 0.0111 | 0.0134 | 0.0161 |
| 25 km, medium noise | T V S0 S3 S4 S4b S4c | 5520 | 0.0253 | 0.0423 | 0.0752 |
| 25 km, high noise | S1 | 797 | 0.0464 | 0.0577 | 0.0678 |
| 10 km, medium noise | S2a | 756 | 0.0201 | 0.0327 | 0.0422 |
| 50 km, medium noise | S2b | 773 | 0.0287 | 0.0466 | 0.0582 |

Noise levels (`benchmark/scenarios.py`): drift as three OU angles (tau 300 s) plus Raman
noise (co-propagating, power jumps of size 0.15).
- medium: theta offset 0.09, sigmas theta 0.045 / phi 0.08 / chi 0.045 rad, Raman 3 mW
- high: theta offset 0.15, sigmas 0.025 / 0.08 / 0.04 rad, Raman 8 mW
- low: sigmas 0.02 / 0.03 / 0.02 rad, Raman 1 mW (only measured, not used in a test set)

## Main results

AUC (threshold-free):

| detector | S0 | S1 | S2a | S2b | S3 | S4 | S4b | S4c |
|---|---|---|---|---|---|---|---|---|
| D0 qber_threshold | 0.988 | 0.997 | 0.991 | 0.985 | 0.895 | 1.000 | 0.999 | 0.799 |
| D1 xgb_window | 1.000 ± 0.000 | 0.999 ± 0.000 | 1.000 | 0.998 ± 0.000 | 0.961 ± 0.000 | 1.000 | 1.000 ± 0.000 | 0.924 ± 0.005 |
| D2 xgb_temporal | 1.000 ± 0.000 | 0.999 ± 0.000 | 1.000 ± 0.000 | 0.999 ± 0.000 | 0.953 ± 0.002 | 1.000 | 1.000 ± 0.000 | 0.916 ± 0.001 |
| D3 lstm | 1.000 ± 0.000 | 0.993 ± 0.002 | 0.850 ± 0.083 | 0.392 ± 0.044 | 0.960 ± 0.002 | 1.000 | 0.997 ± 0.001 | 0.949 ± 0.006 |
| D4 iforest | 0.985 ± 0.000 | 0.894 ± 0.012 | 0.925 ± 0.019 | 0.942 ± 0.007 | 0.982 ± 0.000 | 0.988 ± 0.000 | 0.970 ± 0.003 | 0.728 ± 0.008 |

TPR on attacked windows at the V-calibrated threshold (1% FAR on V):

| detector | S0 | S1 | S2a | S2b | S3 | S4 | S4b | S4c |
|---|---|---|---|---|---|---|---|---|
| D0 qber_threshold | 0.573 | 0.975 | 0.430 | 0.658 | 0.537 | 1.000 | 0.000 | 0.000 |
| D1 xgb_window | 0.994 ± 0.001 | 0.999 ± 0.001 | 0.938 ± 0.003 | 0.986 ± 0.002 | 0.684 ± 0.008 | 1.000 | 0.938 ± 0.002 | 0.300 ± 0.006 |
| D2 xgb_temporal | 0.992 ± 0.001 | 1.000 | 0.942 ± 0.018 | 0.979 ± 0.003 | 0.653 ± 0.020 | 1.000 | 0.941 ± 0.004 | 0.271 ± 0.006 |
| D3 lstm | 0.994 ± 0.001 | 1.000 | 1.000 | 1.000 | 0.898 ± 0.008 | 1.000 | 0.914 ± 0.014 | 0.455 ± 0.045 |
| D4 iforest | 0.535 ± 0.039 | 0.947 ± 0.017 | 1.000 | 1.000 | 0.811 ± 0.059 | 0.764 ± 0.067 | 0.439 ± 0.007 | 0.108 ± 0.027 |
| D0 qber > 0.11 | 0.002 | 0.191 | 0.005 | 0.007 | 0.227 | 0.024 | 0.000 | 0.000 |

Realized false alarm rate on honest windows at that threshold (target 0.01):

| detector | S0 | S1 | S2a | S2b | S3 | S4 | S4b | S4c |
|---|---|---|---|---|---|---|---|---|
| D0 qber_threshold | 0.000 | 0.046 | 0.000 | 0.001 | 0.014 | 0.029 | 0.000 | 0.000 |
| D1 xgb_window | 0.000 | 0.204 ± 0.007 | 0.000 | 0.030 ± 0.002 | 0.012 ± 0.001 | 0.029 | 0.000 | 0.001 ± 0.001 |
| D2 xgb_temporal | 0.000 | 0.191 ± 0.035 | 0.000 | 0.021 ± 0.006 | 0.012 ± 0.001 | 0.029 | 0.000 | 0.001 ± 0.001 |
| D3 lstm | 0.006 ± 0.002 | 0.673 ± 0.009 | 1.000 | 1.000 | 0.064 ± 0.005 | 0.008 ± 0.004 | 0.005 ± 0.001 | 0.006 ± 0.002 |
| D4 iforest | 0.002 ± 0.001 | 0.442 ± 0.042 | 1.000 | 1.000 | 0.019 ± 0.004 | 0.026 ± 0.004 | 0.000 | 0.002 ± 0.001 |
| D0 qber > 0.11 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

AUC change from S0:

| detector | S1 | S2a | S2b | S3 | S4 | S4b | S4c |
|---|---|---|---|---|---|---|---|
| D0 qber_threshold | +0.008 | +0.002 | -0.003 | -0.094 | +0.012 | +0.011 | -0.190 |
| D1 xgb_window | -0.001 | +0.000 | -0.001 | -0.039 | +0.000 | -0.000 | -0.075 |
| D2 xgb_temporal | -0.000 | +0.000 | -0.001 | -0.047 | +0.000 | +0.000 | -0.084 |
| D3 lstm | -0.007 | -0.150 | -0.607 | -0.040 | +0.000 | -0.003 | -0.051 |
| D4 iforest | -0.091 | -0.060 | -0.043 | -0.003 | +0.003 | -0.015 | -0.257 |

Episode detection, median delay and TPR per attack type are in `results.csv` and
`per_attack.csv`; the QBER of attacked windows in S4, S4b and S4c is in `attacked_qber.csv`;
figures in `figures/`.

## Findings

- **S0, same conditions.** D1 to D3 detect about 99% of attacked windows at 1% false alarms.
  The QBER alone (D0) ranks well (AUC 0.99) but catches 57% at the calibrated threshold, and
  the standard abort rule qber > 0.11 catches almost nothing (0.2%): these attacks stay far
  below 11%.
- **S1, more noise.** Rankings hold (AUC 0.99 or more for D0 to D3), but the thresholds set on
  V are now too low: realized false alarms rise to 5% (D0), about 20% (D1, D2), 44% (D4) and
  67% (D3). Under a noise shift the threshold, not the model, fails first.
- **S2, other distance.** The click rate changes (0.028 per pulse at 25 km, 0.049 at 10 km,
  0.010 at 50 km). D3 and D4 rely on absolute rates and alarm on every honest window
  (false alarm rate 1.0); D3's AUC at 50 km falls to 0.39, below chance. The XGBoost
  detectors and D0 are almost unaffected.
- **S3, unseen attacks.** Loss DoS leaves the QBER unchanged: D0 catches 10% of it, D1/D2
  about 40%, D4 (one-class) all of it. Faraday rotation raises the QBER and is caught best by
  D0 to D3 (84 to 87%). No detector is best on both; D3 has the best average TPR (0.90).
- **S4, adaptive attacker under 11%.** The v1 attacker aims under the standard abort rule, at
  QBER about 0.10. That is far above the calibrated thresholds (0.058 for D0), so it does not
  hide from them: every calibrated detector catches it (AUC 1.0 for D0 to D3); only the fixed
  0.11 rule misses it (TPR 2.4%).
- **S4b, attacker under D0's alarm level.** Attacked windows have QBER 0.048 on average and
  never exceed D0's threshold (`attacked_qber.csv`, max 0.0578). D0 still ranks them almost
  perfectly (AUC 0.999) but raises no alarm (TPR 0). The ML detectors that look at more than
  the QBER still catch most of it: D1 and D2 94%, D3 91%. D4 catches the jamming (99%) but
  almost none of the intercept-resend (2%), so 44% overall.
- **S4c, attacker inside the honest spread.** Attacked windows have QBER 0.035 on average,
  below the honest 95th percentile. D0 drops to AUC 0.80 and TPR 0. The other detectors lose
  most of their detection rate at 1% false alarms: D3 46%, D1 30%, D2 27%, D4 11%
  (AUC 0.73 to 0.95). Intercept-resend is harder to see than jamming: D3 catches 31% of it
  and 77% of the jamming. No detector holds up against an attacker that knows the alarm level.
- **History.** D2 (temporal statistics over 10 windows) is not better than D1 (current window
  only). Our windows already hold about 10,000 sifted bits, so a single window is informative.
  Alarms come in the first attacked window of an episode (median delay 0 for all detectors).

## Detectors: what comes from the papers and what we chose

None of the papers publishes code; D2 to D4 are our implementations in their spirit.

**D0 `qber_threshold`.** Score = QBER. Reported with the V-calibrated threshold and with the
standard abort rule qber > 0.11.

**D1 `xgb_window`.** XGBoost on the current window's 46 features. Control for D2.
n_estimators 300, max_depth 4, learning_rate 0.05, subsample 0.8, colsample_bytree 0.8,
early stopping on V after 30 rounds.

**D2 `xgb_temporal`.** Isha et al. 2026, "Beyond the QBER Threshold: A Temporal QBER Based
Machine Learning Framework for Multi Attack Detection in BB84 QKD", arXiv:2608.04047.
- From the paper: XGBoost on temporal statistics of the QBER series, grouped as statistical,
  burst/instability, basis-dependent and channel-interaction features.
- Our choices: 14 signals (QBER, QBER per basis and their difference, click and double-click
  rate, detector balance, discarded-round correlations, signal and decoy gain, decoy
  estimates, short inter-click gaps) over the last 10 windows; for each, mean, std, min, max,
  last minus mean, slope, largest step, lag-1 autocorrelation (112 features), plus the
  current window's 46 features. Same XGBoost settings as D1.
- Differences: the paper's windows are 50 sifted bits and its full 63-feature list is not
  published; our windows hold about 10,000 sifted bits. Their spectral group (DFT energy,
  spectral entropy) is replaced by lag-1 autocorrelation, because 10 points are too few for a
  spectrum. They classify 8 classes with a random 80/20 split and tune with 5-fold CV; we
  detect attack vs honest with fixed hyperparameters.

**D3 `lstm`.** Classical LSTM baseline of Al-Kuwari et al. 2026, "Resisting Quantum Key
Distribution Attacks Using Quantum Machine Learning", IET Quantum Communication 7(1),
e70028, arXiv:2509.14282.
- From the paper: one LSTM layer with hidden size 32, standardized inputs, early stopping on
  validation loss with patience 5.
- Our choices: 10 time steps of all 46 standardized features (the first window is repeated
  at the start of a run), dropout 0.1, linear layer to one logit, BCE loss, Adam lr 1e-3,
  batch 256, at most 40 epochs, CPU, deterministic.
- Differences: the paper feeds its 9 features of one sample as a 9-step sequence; we use the
  time-series reading. It uses AdamW (lr 5e-4, cosine restarts), batch 64, Gaussian input
  noise and a multi-class cross-entropy loss. QLSTM is not included.

**D4 `iforest`.** One-class detector of Mohamed & Al-Kuwari 2026, "Adversarial Learning Game
for Intrusion Detection in Quantum Key Distribution", arXiv:2603.03502.
- From the paper: a one-class model trained on honest telemetry only (decoy statistics,
  timing histogram, per-detector click imbalance, double-click rate), threshold at 1% false
  alarms on honest validation data.
- Our choices: Isolation Forest (the paper names it as one option) with 300 trees on the
  current window's 46 standardized features; score = -score_samples. Our features cover their
  telemetry groups but are not their exact residuals and moments.
- Differences: no temporal LSTM/TCN blended into the score, no adversarial co-training.

## Limitations

- D2 to D4 are re-implementations in the spirit of the papers, so our numbers are not
  comparable to the numbers those papers report.
- No hyperparameter search.
- QLSTM and adversarial training are not included.
- One simulator, so the "changed conditions" are changes within our physical model.

## Deviations from the task

- OpenMP runs single-threaded (`OMP_NUM_THREADS=1`, set by `qkd_bench.detectors`). On macOS,
  xgboost, torch and scikit-learn wheels load three OpenMP runtimes, which crash when used
  multi-threaded in one process. Models are single-threaded anyway for reproducibility, and
  the evaluation runs each detector and seed in its own process.
- Raman power jumps of size 0.15 instead of the package default 0.3, so that honest QBER at
  high noise stays below 8%.
- An extra honest-only set `C_low` (25 km, low noise, 5 seeds) is generated only to measure
  the low noise level for `natural_qber.csv`.
- The `ml` extra does not list matplotlib: SeQUeNCe already requires it.
- Data generation took 62 minutes on 8 jobs (Apple M4), slightly above the expected 30 to 60;
  no seeds were removed. The 10 km runs are the slowest (about 200 s each).
- S4b and S4c were added in v0.2.1 and generated into a separate folder (`data/bench_v1_s4`,
  7 minutes); the v1 data were not regenerated. The S0 to S4 results are bit-identical to
  v0.2.0. Their honest windows join the "25 km, medium noise" row of `natural_qber.csv`, so
  that row differs slightly from v0.2.0.

## Observations

- In the S4, S4b and S4c runs with both adaptive attacks, the two attacks share one QBER budget. When both
  are scheduled, intercept-resend (which acts first) takes the whole budget, so windows are
  labelled either `intercept_resend` or `jamming`, never both.
- Honest windows of one run are correlated (drift changes over minutes), so the 1% threshold
  on V rests on the excursions of a few runs. On S0, with the same conditions, the realized
  false alarm rate is 0 to 0.6% rather than exactly 1%.
- D3 trained for the full 40 epochs with every model seed: the validation loss kept falling,
  so early stopping (patience 5) never triggered.
