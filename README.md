# qkd-bench

A test bed for benchmarking ML attack detectors for BB84 QKD, built on
[SeQUeNCe](https://github.com/sequence-toolbox/SeQUeNCe) 1.3.1.

Every scenario produces a sequence of labelled windows: the observables Alice and
Bob would see (per-basis QBER, decoy yields, double clicks, timing statistics, ...)
plus the ground truth (which attack is on, drift angles, Raman level, ...). The same
seed gives bit-identical output, and switching an attack on changes only the
windows it is active in.

Can Emir Bora, Göksel Deniz Çelik, Boğaziçi University.
Advisor: Prof. Dr. Fatih Alagöz.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                      # 63 tests, ~45 s; every module checked against theory
python experiments/demo_dataset.py --out data/demo --jobs 8
```

## What comes from SeQUeNCe and what we added

| Part | Source | Module |
|---|---|---|
| Event-driven timeline, photons, polarization measurement | SeQUeNCe | |
| BB84 sifting and key bookkeeping | SeQUeNCe (patched) | `protocol.BenchBB84` |
| Detector efficiency, dark counts | SeQUeNCe (own random streams) | `hardware.AfterpulsingDetector` |
| Dead time (exact, non-paralyzable), afterpulsing | added | `hardware.AfterpulsingDetector` |
| Decoy-state source with Poisson multi-photon pulses | added | `hardware.DecoyLightSource` |
| Fiber loss with a seeded effect pipeline | added | `channel.BenchChannel` |
| Polarization drift on three Poincaré axes, optional tracking | added | `noise.PolarizationDrift` |
| Raman noise from distance, direction, filter, gate, traffic | added | `noise.RamanSource` |
| A1 intercept-resend: fixed / scheduled / adaptive | added | `attacks.InterceptResend` |
| A2 partial jamming: fixed / scheduled / adaptive | added | `attacks.PartialJammer` |
| A3 low-rate DoS by extra loss (Dai et al. 2022) | added | `attacks.LossAttack` |
| A4 Faraday rotation (Daschner et al. 2019) | added | `attacks.FaradayAttack` |
| Per-window count tables, features, decoy estimates | added | `logger`, `features` |
| Parallel runs with failure isolation, dataset files | added | `runner` |

SeQUeNCe's Cascade error correction exists but is not in the loop: features come from sifted data.

## SeQUeNCe 1.3.1 issues we work around

Found while checking the simulator; each is handled in this package and most have a test.

1. **Bob's slot grid drifts 1 ps per batch.** `BB84.end_photon_pulse` sets
   `start_time = now`, one picosecond before the batch ends. After a few hundred
   batches Bob's bits land in the wrong slots and a noiseless link shows ~50% QBER.
   Both sides now take batch times from `WindowClock` (`test_ideal_link_...`: 800 batches at 0%).
2. **`polarization_fidelity` is unseeded and i.i.d.** The channel has no owner, so it
   draws from a fresh `default_rng()`. Runs are not reproducible, and the error is a
   random angle per photon, not drift. We set it to 1 and use seeded effects.
3. **`LightSource.phase_error` crashes** for polarization encoding (numpy array vs tuple).
4. **Message dispatch uses `type(protocol) == ...`**, so BB84 subclasses get no messages.
5. **`update_detector_params` / `update_lightsource_params`** silently do nothing for subclasses.
6. **BB84 reports one mixed QBER per key and drops double clicks.** We record both detectors per slot.
7. **BB84 uses the global numpy generator**; it is seeded from its own stream and each scenario runs in its own process.
8. **Dead time from a count rate with `ceil`** is 1 ps too long for some values (3, 15, 30 ns); ours is exact.
9. **Clicks in the last half slot of a batch are lost** in `get_bits`; ours carries them to the next batch.
10. **Speed.** `Photon.__init__` validation took ~40% of run time, and every photon
    was an event although ~90% are lost in 50 km of fiber. Photons are now built without
    redundant checks and handed to the channel directly: 7.6x faster (~800k pulses/s per core).

## Model

```
Alice (decoy source) --[ Eve: IR, loss DoS, Faraday | fiber loss | drift ]--> Bob (beam splitter, 2 detectors)
                                                                         ^
                                          Raman photons, jammer photons (at Bob's slots)
```

* **Windows and macro time.** A window is `pulses_per_batch x batches_per_window`
  consecutive pulses (default 1M pulses, 1 ms at 1 GHz, ~5k sifted bits at 50 km).
  Window k stands for the link at real time `k * macro_dt_s`; slow processes (drift,
  traffic, attack schedules) are precomputed per window and held constant inside it.
* **Gap between windows.** Real windows are `macro_dt_s` apart, so window k-1's QBER is
  public before window k starts. Windows are separated by an idle gap in simulation time
  (`qdelay + 3 cdelay + batch`) so this holds in the simulation too, independent of
  distance and window size. The gap also stops dead time and afterpulses leaking between
  windows. Idle time costs nothing: no pulses are sent.
* **Drift.** `U = R_S3(θ) R_S1(φ) R_S2(χ)`; each angle is offset + Ornstein-Uhlenbeck
  (θ also diurnal). θ errs in both bases and leaves a discarded-round correlation
  C_ZX = sin 2θ; φ errs only in X; χ only in Z. With `tracking_period_s` the residual
  misalignment resets periodically, like an active polarization controller.
* **Raman.** In-gate rate at Bob = P/(hν) · β · Δλ · geometry · gate_fraction with
  geometry L e^{-αL} (co-propagating) or (1 - e^{-2αL})/2α (counter). Launch power
  changes in steps (lit channels added or dropped) with a small wobble; average optical
  power does not follow data load. Defaults (β = 1e-10 /(km·nm), 0.8 nm, 10% gate) are
  order-of-magnitude values to be calibrated against Eraerds 2010 / Patel 2012.
* **Intercept-resend.** Eve at Alice's output decides per pulse, measures in a random
  basis and resends the same photon number (click rate unchanged).
* **Jammer.** Unpolarized photons at Bob, rate calibrated so the pooled sifted QBER rises
  by the target (signal, dark counts and Raman included; the fixed policy assumes no
  natural QBER, so the realized increase is (1 - 2 e0) x target).
* **Adaptive attackers (`policy="cap"`).** They estimate the natural QBER from the last
  three disclosed windows (removing their own contribution) and aim at `qber_cap - margin`.
  IR and jammer share one budget when both run. Statistical noise (~0.004 per window at
  50 km) and drift between windows mean some windows still cross the cap.
* **Loss DoS / Faraday.** Extra loss in bursts (QBER unchanged, click rate drops); or a
  coherent rotation (errors in both bases plus a discarded-round correlation, like drift).
* **Seeding.** Every random source has its own stream derived from (seed, name). Bob's
  per-photon streams are reseeded every window, so switching an attack on changes only
  the windows it is active in (`test_attack_changes_only_the_windows_it_is_active_in`).

## Output

```
data/<run>/windows.csv            features + labels, one row per window
data/<run>/scenarios/<name>.json  exact config
data/<run>/scenarios/<name>.npz   counts[window, class, a_basis, b_basis, a_bit, outcome], ici, axis metadata
data/<run>/meta.json              versions, wall time, pulses, failures
```

`outcome`: 0 no click, 1 detector 0 only, 2 detector 1 only, 3 double click. Any other
window statistic can be recomputed from the count table without re-running.

**Features:** `qber`, `qber_z`, `qber_x` (single clicks, as BB84 reports), `click_rate`,
`double_click_rate`, `d1_share`, `corr_zx`, `corr_xz`, `gain_*`/`qber_*` per intensity
class, decoy estimates `y0`, `y1_lower`, `e1_upper`, `skr_asym` (bits per signal pulse;
squashing model for double clicks) per window and pooled over 5 windows (`*_r5`), and the
inter-click interval histogram `ici_*`.

**Labels** (every column is present in every row; disabled modules give neutral values):
`attack` (e.g. `none`, `intercept_resend`, `jamming+loss`), `is_attack`, `ir_scheduled`,
`ir_active`, `ir_fraction`, `ir_attacked_share`, `ir_info_window`, `jam_scheduled`,
`jam_active`, `jam_target_increase`, `jam_rate`, `jam_injected`, `jam_info_window`,
`loss_active`, `loss_extra_db`, `faraday_active`, `faraday_rotation`, `drift_theta/phi/chi`,
`drift_err_z/x` (per-photon error; measured QBER is slightly lower because multi-photon
pulses turn some errors into discarded double clicks), `raman_power_mw`, `raman_rate`,
`raman_injected`. An attack counts as active only if it actually touched the window
(adaptive fractions below `min_fraction` are set to zero).

## Validation (tests/)

| Check | Expected | Test file |
|---|---|---|
| Noiseless link, 800 batches | QBER = 0 | `test_baseline` |
| Click rate; dead time | 1 - exp(-μTη); r/(1 + rτ) per detector | `test_baseline` |
| Our counts vs SeQUeNCe BB84 | identical sifted bit count; errors consistent | `test_baseline` |
| `get_bits` vs SeQUeNCe's `QKDNode.get_bits` | identical bits on random clicks | `test_baseline` |
| Drift θ / φ / χ / combined | QBER per basis from the exact Poisson expression | `test_noise` |
| Drift window alignment | alternating θ hits exactly the right windows | `test_noise` |
| Raman | extra clicks and QBER; slot and basis alignment; distance/direction scaling | `test_noise` |
| Full / 20% intercept-resend | 25% / 5% QBER, click rate unchanged, no correlation | `test_attacks` |
| Jammer | target increase on a test link and on the default 50 km link | `test_attacks` |
| Adaptive IR, jammer, both | use window k-1, stay near the cap, share the budget | `test_attacks` |
| Loss DoS, Faraday | click drop at constant QBER; rotation errors with correlation | `test_attacks` |
| Decoy yields, Ma et al. bounds | Poisson model; Y1 = 0.15405 exactly (LP-checked) | `test_hardware` |
| Afterpulsing | rate p, lost-in-dead-time accounting, ~p/2 QBER, short gaps | `test_hardware` |
| Reproducibility, common random numbers, schema, validation, runner | | `test_repro` |

## Limitations

* Free-running detector model with slot-aligned noise; no detector efficiency mismatch,
  blinding or time-shift attack yet.
* Single-exponential afterpulsing whose probability does not depend on the hold-off.
* Decoy estimates are asymptotic (no finite-key corrections); per-window values are noisy,
  use the pooled `*_r5` columns.
* Eve is ideal (perfect detector, at Alice's output) and knows the link parameters when
  calibrating the jammer.
* Raman defaults are order-of-magnitude values; calibrate them against measurements.
