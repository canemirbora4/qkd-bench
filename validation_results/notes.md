# Notes

## Results that do not match theory (|z| > 3, five seeds pooled)

| experiment | setting | z vs requested theory | z vs refined model | reason |
|---|---|---|---|---|
| exp1 | f=0.3 | -3.4 | -1.3 | multi-photon pulses (see below) |
| exp1 | f=0.8 | -3.3 | -0.8 | multi-photon pulses (see below) |
| exp1 | f=1.0 | -3.3 | -0.8 | multi-photon pulses (see below) |
| exp2 | theta=6 deg | -3.1 | -1.4 | multi-photon pulses (see below) |
| exp2 | theta=14 deg | -4.0 | -0.5 | multi-photon pulses (see below) |
| exp2 | theta=16 deg | -3.7 | 0.1 | multi-photon pulses (see below) |
| exp2 | theta=18 deg | -3.6 | 0.5 | multi-photon pulses (see below) |
| exp2 | theta=20 deg | -4.0 | 0.2 | multi-photon pulses (see below) |
| exp7 | 100 mW noise clicks | -4.2 | 0.0 | click attribution in shared ticks (see below) |
| exp8 | target 0.02 | -5.3 | -0.8 | jammer calibration ignores signal/jam coincidences (see below) |
| exp8 | target 0.04 | -6.1 | 0.1 | jammer calibration ignores signal/jam coincidences (see below) |
| exp8 | target 0.06 | -7.5 | -0.2 | jammer calibration ignores signal/jam coincidences (see below) |
| exp8 | target 0.08 | -7.1 | 1.1 | jammer calibration ignores signal/jam coincidences (see below) |

Unexplained (|z| > 3 also against the refined model): 0

"Requested theory" is the formula given in the task; "refined model" adds one effect the
requested formula leaves out. Three effects explain every flagged row:

1. **Multi-photon pulses (exp1, exp2).** Pulses carry a Poisson number of photons
   (mu = 0.5) and BB84 discards double clicks. A single click is wrong only if every
   detected photon of the pulse went to the wrong detector, so the measured QBER is a bit
   below f/4 or sin^2(theta). Exact value for mean detected photons m = mu*eta*T = 0.079:
   QBER = (exp(m e) - 1) / ((exp(m e) - 1) + (exp(m (1-e)) - 1)) for drift with per-photon error
   e, and the analogous expression for intercept-resend ("theory_poisson"). The difference
   is about 1-2% relative, which is many standard deviations with ~190,000 sifted bits.
2. **Coincidences in one tick (exp8).** The jammer's calibration (module code, unchanged)
   assumes jam clicks and signal clicks never share a tick. When they do, half the time they
   hit the same detector (one correct click) and half the time they make a discarded double
   click, so the realized increase is below the target by about the signal click
   probability (7.6% at 10 km; ~1% at the default 50 km). "theory_coincidence" includes this
   and matches. **This is a real calibration inaccuracy of the jammer at short distances.**
3. **Click attribution in shared ticks (exp7 n_noise_clicks).** When a signal photon and a
   Raman photon reach the same detector in the same tick, the detector clicks once, and the
   click is attributed to whichever event the simulator processes first. Noise clicks are
   therefore under-counted by about p_s/4 (1.9%); "theory_p_noise_attributed" includes
   this. The physics (total clicks, QBER) is unaffected; the QBER column matches the
   coincidence model.


### exp1 intercept-resend (5 seeds pooled)

| f | n_sifted | n_err | qber | theory_f_over_4 | z_vs_f_over_4 | theory_poisson | z_vs_poisson |
|---|---|---|---|---|---|---|---|
| 0 | 188853 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0.1 | 188673 | 4577 | 0.024259 | 0.025 | -2.0619 | 0.024531 | -0.7649 |
| 0.2 | 188476 | 9424 | 0.050001 | 0.05 | 0.0021138 | 0.049111 | 1.7879 |
| 0.3 | 188322 | 13735 | 0.072934 | 0.075 | -3.4046 | 0.073739 | -1.3381 |
| 0.4 | 188129 | 18620 | 0.098975 | 0.1 | -1.4825 | 0.098417 | 0.81261 |
| 0.5 | 187917 | 23121 | 0.12304 | 0.125 | -2.5712 | 0.12314 | -0.13748 |
| 0.6 | 187729 | 27730 | 0.14771 | 0.15 | -2.7752 | 0.14792 | -0.24982 |
| 0.7 | 187556 | 32335 | 0.1724 | 0.175 | -2.9613 | 0.17274 | -0.38953 |
| 0.8 | 187409 | 36902 | 0.19691 | 0.2 | -3.3483 | 0.19762 | -0.77099 |
| 0.9 | 187146 | 41616 | 0.22237 | 0.225 | -2.7227 | 0.22254 | -0.17328 |
| 1 | 186972 | 46133 | 0.24674 | 0.25 | -3.2579 | 0.24751 | -0.77513 |

### exp2 static drift (5 seeds pooled; z uses Z and X together)

| theta_deg | n_sifted_Z | n_err_Z | qber_Z | n_sifted_X | n_err_X | qber_X | theory_sin2 | z_vs_sin2 | theory_poisson | z_vs_poisson |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 94316 | 0 | 0 | 94537 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2 | 94306 | 107 | 0.0011346 | 94529 | 102 | 0.001079 | 0.001218 | -1.3853 | 0.0011707 | -0.81275 |
| 4 | 94282 | 419 | 0.0044441 | 94504 | 411 | 0.004349 | 0.004866 | -2.9312 | 0.0046793 | -1.8003 |
| 6 | 94243 | 985 | 0.010452 | 94472 | 937 | 0.0099183 | 0.010926 | -3.0987 | 0.010514 | -1.4046 |
| 8 | 94166 | 1772 | 0.018818 | 94403 | 1714 | 0.018156 | 0.019369 | -2.7808 | 0.018658 | -0.5486 |
| 10 | 94084 | 2751 | 0.02924 | 94331 | 2733 | 0.028972 | 0.030154 | -2.6594 | 0.029082 | 0.062477 |
| 12 | 93999 | 3995 | 0.0425 | 94245 | 3911 | 0.041498 | 0.043227 | -2.6211 | 0.041752 | 0.53485 |
| 14 | 93908 | 5317 | 0.056619 | 94117 | 5284 | 0.056143 | 0.058526 | -3.9631 | 0.056625 | -0.45751 |
| 16 | 93786 | 6931 | 0.073902 | 93998 | 6914 | 0.073555 | 0.075976 | -3.676 | 0.073646 | 0.13625 |
| 18 | 93673 | 8710 | 0.092983 | 93876 | 8743 | 0.093133 | 0.095492 | -3.5854 | 0.092754 | 0.45496 |
| 20 | 93560 | 10673 | 0.11408 | 93754 | 10688 | 0.114 | 0.11698 | -3.9582 | 0.11387 | 0.22506 |

### exp3 loss (5 seeds pooled)

| distance_km | n_pulses | n_clicks | p_click | theory | z |
|---|---|---|---|---|---|
| 1e-06 | 20000000 | 2347674 | 0.11738 | 0.1175 | -1.6581 |
| 10 | 20000000 | 1516468 | 0.075823 | 0.07584 | -0.27426 |
| 25 | 20000000 | 774645 | 0.038732 | 0.038757 | -0.58304 |
| 50 | 20000000 | 248085 | 0.012404 | 0.012422 | -0.72474 |
| 75 | 20000000 | 78657 | 0.0039328 | 0.003945 | -0.87001 |
| 100 | 20000000 | 24999 | 0.00125 | 0.0012492 | 0.092542 |

### exp4 decoy gains (5 seeds pooled)

| distance_km | intensity_label | mu | n_pulses_sent | n_clicks | gain | theory_gain | z | n_sifted | n_err | qber |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 | signal | 0.5 | 8002230 | 606465 | 0.075787 | 0.07584 | -0.56243 | 303628 | 0 | 0 |
| 10 | decoy | 0.1 | 1498317 | 23352 | 0.015585 | 0.01565 | -0.63797 | 11619 | 0 | 0 |
| 10 | vacuum | 0 | 499453 | 0 | 0 | 0 | 0 | 0 | 0 | nan |
| 50 | signal | 0.5 | 40004754 | 496189 | 0.012403 | 0.012422 | -1.0821 | 248227 | 0 | 0 |
| 50 | decoy | 0.1 | 7496413 | 18321 | 0.002444 | 0.0024969 | -2.9027 | 9160 | 0 | 0 |
| 50 | vacuum | 0 | 2498833 | 0 | 0 | 0 | 0 | 0 | 0 | nan |

### exp5 dark counts (5 seeds pooled)

| dark_count_setting | n_ticks | n_clicks | p_click | theory | z |
|---|---|---|---|---|---|
| 10000 | 625000000 | 12523 | 2.0037e-05 | 2e-05 | 0.20684 |
| 100000 | 65000000 | 13025 | 0.00020038 | 0.00019998 | 0.2307 |
| 1000000 | 10000000 | 20048 | 0.0020048 | 0.001998 | 0.48146 |
| 10000000 | 5000000 | 98841 | 0.019768 | 0.019801 | -0.53169 |

### exp6 afterpulsing (excess = sum over k = 11..160 of [P(click at k | real click) - baseline]; mean and standard error over the 5 seeds)

| afterpulse_setting | n_conditioning_clicks | baseline_click_prob | p_click_k1_to_10 | p_click_k11_to_60 | excess_k11_to_160_mean | excess_std_error | model_excess | z |
|---|---|---|---|---|---|---|---|---|
| 0 | 232327 | 0.011707 | 0.0057918 | 0.011754 | 0.00042438 | 0.0060702 | 0 | 0.069913 |
| 0.02 | 232058 | 0.011927 | 0.0059257 | 0.01217 | 0.015086 | 0.0058948 | 0.016678 | -0.2701 |
| 0.05 | 231657 | 0.012257 | 0.0061298 | 0.012807 | 0.03938 | 0.0054569 | 0.041535 | -0.3948 |
| 0.1 | 230886 | 0.012836 | 0.0064556 | 0.013881 | 0.076953 | 0.0057966 | 0.082505 | -0.95773 |

### exp7 Raman (5 seeds pooled)

| raman_level | rate_per_s | n_pulses | n_noise_clicks | p_noise_click | theory_p_noise | z_vs_theory | theory_p_noise_attributed | z_vs_attributed | n_sifted | n_err | qber | theory_qber | z_qber |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 5000000 | 0 | 0 | 0 | 0 | 0 | 0 | 188853 | 0 | 0 | 0 | 0 |
| 1 | 3.9386e+05 | 5000000 | 497 | 9.94e-05 | 9.8461e-05 | 0.21165 | 9.6594e-05 | 0.63843 | 189057 | 100 | 0.00052894 | 0.00059922 | -1.2487 |
| 3 | 1.1816e+06 | 5000000 | 1472 | 0.0002944 | 0.00029535 | -0.12407 | 0.00028975 | 0.61045 | 189483 | 310 | 0.001636 | 0.0017934 | -1.6186 |
| 10 | 3.9386e+06 | 5000000 | 4790 | 0.000958 | 0.00098417 | -1.8664 | 0.00096551 | -0.54088 | 190984 | 1128 | 0.0059063 | 0.0059282 | -0.12518 |
| 30 | 1.1816e+07 | 5000000 | 14551 | 0.0029102 | 0.0029496 | -1.6251 | 0.0028937 | 0.68737 | 195402 | 3449 | 0.017651 | 0.017373 | 0.94065 |
| 100 | 3.9386e+07 | 5000000 | 48066 | 0.0096132 | 0.0097983 | -4.2009 | 0.0096125 | 0.016568 | 210633 | 11475 | 0.054479 | 0.053566 | 1.8601 |

### exp8 partial jamming (5 seeds pooled; baseline QBER is 0, so qber = increase)

| jam_level | n_pulses | n_clicks | n_sifted | n_err | qber | theory_target | z_vs_target | theory_coincidence | z_vs_coincidence |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 5000000 | 378537 | 188853 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0.01 | 5000000 | 385821 | 192405 | 1846 | 0.0095943 | 0.01 | -1.7883 | 0.0092627 | 1.5187 |
| 0.02 | 5000000 | 393016 | 195856 | 3587 | 0.018314 | 0.02 | -5.3281 | 0.018568 | -0.83016 |
| 0.04 | 5000000 | 408887 | 203450 | 7601 | 0.037361 | 0.04 | -6.0755 | 0.037306 | 0.12996 |
| 0.06 | 5000000 | 426376 | 211730 | 11882 | 0.056119 | 0.06 | -7.5203 | 0.056217 | -0.19658 |
| 0.08 | 5000000 | 445363 | 220798 | 16765 | 0.075929 | 0.08 | -7.0509 | 0.075303 | 1.1141 |

### exp9 adaptive attacker (seed 0, cap 0.11, margin 0.01)

Windows with the attack active: 29/30; mean QBER in active windows 0.0989 (aim 0.10); max QBER 0.1107; windows above 0.11: 1.

## How each experiment was run

- Isolation: every other noise source and attack off; dark counts 0, afterpulsing 0,
  dead time 1 ps, decoys off (single intensity mu = 0.5), 10 km, efficiency 0.25, 1 GHz.
- exp1, exp2, exp7, exp8: 1,000,000 pulses per seed (about 38,000 sifted bits per seed).
- exp3: 4,000,000 pulses per seed (at least 5,000 clicks at 100 km).
  **0 km is not allowed by our config (distance must be > 0); 1e-6 km (1 mm) stands in for it.**
- exp4: decoys on (0.5 / 0.1 / 0 with probabilities 0.8 / 0.15 / 0.05), dark counts off,
  2,000,000 pulses per seed at 10 km and 10,000,000 at 50 km. The vacuum class therefore has
  no clicks at all (no dark counts), as expected.
- exp5: "no light" = mu_signal 1e-9 and 1000 dB/km fiber. Each setting runs until about 2,500
  clicks are expected. **Our default dark-count rate (1e3 /s per detector) is not included:
  2,000 clicks would need 1e9 ticks per seed.** n_clicks counts ticks with at least one click
  (either detector), so the theory is 1 - exp(-2 D tau).
- exp6: 50 km, dead time 10 ns, afterpulse delay mean 50 ns, 4,000,000 pulses per seed.
  "Real click" = a click that is not itself an afterpulse (photon or dark count); afterpulses
  are tagged by wrapping the detector methods in the validation script (module code
  unchanged). n_clicks_at_k counts ticks k after a real click with a click in either detector.
  baseline_click_prob is the same conditional probability averaged over lags 2000-2990,
  i.e. far from the conditioning click. For k = 1..10 the clicking detector is dead, so only
  the other detector can click (about half the baseline). After the dead time the excess
  follows the exponential afterpulse delay. Model for the summed excess over k = 11..160:
  p * (1 - e^-3) * (1 - lost) - p * shadow, where lost = 10 * r (an afterpulse that falls in
  dead time caused by another click is dropped), shadow = 10 * r (the afterpulse's own dead
  time hides photon clicks), r = click rate of one detector per tick.
  **The summed excess is noisy:** a baseline error of 1e-4 moves the sum by 0.015, and the
  baseline itself is only known to about 5e-5 per seed. Seeds share random streams across
  settings, so the same seed is high (or low) for every setting. As a cross-check, the
  module's own counters give 0.102 realized afterpulses per real click at p = 0.1
  (4,723 afterpulses / 46,264 real clicks, seed 0), i.e. p plus the small cascade minus the
  ~6% lost to dead time.
- exp7: Raman level = classical launch power in mW with our physical model (co-propagating,
  beta = 1e-10 /(km nm), 0.8 nm filter, gate fraction 0.1); power jumps and fluctuations off.
  The resulting in-gate photon rate at Bob is given as rate_per_s in the table. n_noise_clicks
  counts detector clicks caused by Raman photons (counted by wrapping
  BenchQSDetector.receive_noise in the script). The QBER theory is approximate: it ignores
  coincidences of a noise photon and a signal photon in the same tick.
- exp8: jam level = target increase of the pooled sifted QBER; the module calibrates the jam
  photon rate from the link parameters. The level-0 row is the same link without jamming;
  "increase" is measured against it.
- exp9: seed 0, 30 windows 10 s apart, time-varying drift (theta OU, sigma 0.12 rad, tau 120 s)
  plus an adaptive intercept-resend attacker with cap 0.11 and margin 0.01 (aims at 0.10).
  Window 0 has no attack because no QBER has been disclosed yet.
- exp2b: seed 0, theta OU (sigma 0.15 rad, tau 120 s), 30 windows 10 s apart.

## NA columns

None. All requested columns are produced.

## Known limitations

- Free-running detector model with slot-aligned noise photons; no detector efficiency
  mismatch, blinding or time-shift attack yet.
- Afterpulsing has a single exponential trap and does not depend on the hold-off time.
- Decoy estimates in the dataset are asymptotic (no finite-key corrections).
- Eve is ideal (perfect detector, sits at Alice's output) and knows the link parameters
  when calibrating the jammer.
- Raman coefficients are order-of-magnitude defaults; they should be calibrated against
  published measurements.
- Speed: ~0.6-0.8 million pulses per second per core, see performance.csv.

## Performance

| scenario | simulator | n_pulses | wall_time_s | pulses_per_s |
|---|---|---|---|---|
| bb84_10km_no_noise_modules | SeQUeNCe 1.3.1 (unmodified BB84) | 4900000 | 35.569 | 1.3776e+05 |
| bb84_10km_all_noise | SeQUeNCe 1.3.1 + qkd_bench | 10000000 | 25.774 | 3.8799e+05 |
| bb84_10km_all_noise_ir_attack | SeQUeNCe 1.3.1 + qkd_bench | 10000000 | 30.144 | 3.3174e+05 |

## Unit tests

`pytest -q` (63 tests, every module compared with a closed-form expectation):

```
...............................................................          [100%]
63 passed in 43.45s
```
