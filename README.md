# qkd-bench

[![tests](https://github.com/canemirbora4/qkd-bench/actions/workflows/tests.yml/badge.svg)](https://github.com/canemirbora4/qkd-bench/actions/workflows/tests.yml)

A test bed for benchmarking ML attack detectors for BB84 QKD, built on
[SeQUeNCe](https://github.com/sequence-toolbox/SeQUeNCe) 1.3.1. It simulates a decoy-state
BB84 link with realistic noise and attacks and writes a labelled dataset with one row per time
window. Every module is validated against theory; see `validation_results/notes.md`.

## Built on SeQUeNCe

| Group | Built into SeQUeNCe | Added by us |
|---|---|---|
| Hardware | Weak laser source (Poisson photon number); detector efficiency, dark counts, dead time | Decoy source (signal/decoy/vacuum); afterpulsing |
| Channel | Fiber loss; fixed per-photon polarization error | Time-varying polarization drift; Raman noise from classical traffic |
| Attacks | None | Intercept-resend, partial jamming, loss DoS, Faraday rotation (fixed, scheduled or adaptive) |
| Protocol and data | BB84 sifting; Cascade error correction | Per-window telemetry and features; seeded parallel runs to dataset |

We fixed a timing bug in SeQUeNCe's BB84 (Bob's slot grid slid 1 ps per batch) and added
per-slot click logging; see the docstring of `src/qkd_bench/protocol.py`.

## Modules

| Module | File | What it models |
|---|---|---|
| `DecoyLightSource` | `hardware.py` | Pulses with a random intensity class and a Poisson photon number |
| `AfterpulsingDetector` | `hardware.py` | Efficiency, dark counts, exact dead time, afterpulsing |
| `BenchQSDetector` | `hardware.py` | Polarization receiver (beam splitter and two detectors) |
| `BenchChannel` | `channel.py` | Fiber loss and a seeded pipeline of channel effects |
| `PolarizationDrift` | `noise.py` | Drift as rotations about three Poincare axes, optional compensation |
| `RamanSource` | `noise.py` | Raman photons from classical launch power, distance, direction, filter |
| `NoisePhotonInjector` | `injector.py` | Unpolarized photons at Bob's slots (base of Raman and jammer) |
| `InterceptResend` | `attacks.py` | Eve measures a fraction of pulses in a random basis and resends |
| `PartialJammer` | `attacks.py` | Noise photons calibrated to a target QBER increase |
| `LossAttack` | `attacks.py` | Extra channel loss in bursts |
| `FaradayAttack` | `attacks.py` | Polarization rotation imposed by Eve |
| `Adversary` | `attacks.py` | Shared QBER budget of the adaptive attacks |
| `BenchBB84`, `BenchQKDNode` | `protocol.py` | SeQUeNCe's BB84 with the timing fix and click logging |
| `PulseLogger`, features | `logger.py`, `features.py` | Per-window count tables and features |
| `WindowClock` | `timing.py` | Window schedule, slow random processes, attack schedules |
| `Link`, runner | `simulation.py`, `runner.py` | Scenario setup, seeding, parallel runs, dataset files |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
python experiments/demo_dataset.py --out data/demo --jobs 8
```

Reproduce the validation (about 8 minutes on 8 cores):

```bash
python experiments/validation.py --out validation_results --jobs 8
```

## Writing scenarios

`scenarios.json`:

```json
[
  {"name": "clean", "seed": 1, "window": {"n_windows": 20}},
  {"name": "ir_20", "seed": 2, "window": {"n_windows": 20},
   "intercept_resend": {"enabled": true, "fraction": 0.2}}
]
```

```bash
python -m qkd_bench.runner scenarios.json --out data/run1 --jobs 8
```

Any field of `ScenarioConfig` in `config.py` can be overridden by nesting it under its section,
as above; omitted fields keep their defaults. In Python: `updated(cfg, **{"link.distance_km": 25})`.

## Output format

```
data/run1/windows.csv            one row per window: identifiers, features, labels
data/run1/scenarios/<name>.json  exact config of each scenario
data/run1/scenarios/<name>.npz   raw count tables and inter-click histograms
data/run1/meta.json              versions, run times, failures
```

**Rule.** A feature is anything Alice and Bob can compute from their own records plus the public
classical discussion; only features may be detector inputs. Everything else is a label (ground
truth). The groups are exported as `ID_COLUMNS`, `FEATURE_COLUMNS` and `LABEL_COLUMNS`.

Identifiers: `scenario`, `seed`, `window`, `macro_time_s`.

Features:

| Column | Meaning |
|---|---|
| `pulses`, `clicks` | Pulses sent; slots with a click in either detector |
| `click_rate`, `double_click_rate`, `d1_share` | Clicks per pulse; double clicks per click; share of single clicks in detector 1 |
| `sifted_bits`, `sifted_z`, `sifted_x` | Single clicks with matching bases, total and per basis |
| `qber`, `qber_z`, `qber_x` | Error rate of the sifted bits |
| `corr_zx`, `corr_xz` | 2 P(Bob's bit = Alice's bit) - 1 in discarded rounds (Alice Z/Bob X, Alice X/Bob Z) |
| `gain_*`, `qber_*`, `pulses_*` | Per intensity class: `signal`, `decoy`, `vacuum` |
| `y0`, `y1_lower`, `e1_upper`, `skr_asym` | Decoy estimates (Ma et al. 2005, asymptotic); key rate in bits per signal pulse |
| `*_r5` | The same decoy estimates pooled over the last 5 windows |
| `ici_0 .. ici_10`, `ici_short` | Normalized histogram of gaps between clicks (1, 2, 3-4, ..., 257-512, 513+ slots); share of gaps up to 16 slots |

With decoys off, the decoy and vacuum columns and the decoy estimates are absent.

Labels:

| Column | Meaning |
|---|---|
| `is_attack` | True if any attack changed this window |
| `attack` | `none`, `intercept_resend`, `jamming`, `loss`, `faraday`, or a combination joined with `+` (e.g. `intercept_resend+jamming`) |
| `ir_scheduled`, `ir_active` | Intercept-resend schedule on; at least one pulse attacked |
| `ir_fraction`, `ir_attacked_share` | Fraction chosen; realized share of non-empty pulses attacked |
| `jam_scheduled`, `jam_active` | Jammer schedule on; photons injected |
| `jam_target_increase`, `jam_rate`, `jam_injected` | Target QBER increase; photons per second; photons injected |
| `loss_active`, `loss_extra_db` | Loss attack on; extra loss in dB |
| `faraday_active`, `faraday_rotation` | Faraday attack on; rotation in rad |
| `ir_info_window`, `jam_info_window` | Adaptive attacker only: the disclosed window whose QBER it used (-1 if none) |
| `drift_theta`, `drift_phi`, `drift_chi` | Drift angles in rad |
| `drift_err_z`, `drift_err_x` | Per-photon error probability caused by drift |
| `raman_power_mw`, `raman_rate`, `raman_injected` | Classical launch power; Raman photons per second at Bob; photons injected |

An attack is `scheduled` when its schedule is on and `active` only if it actually changed the
window; an adaptive attacker can be scheduled but inactive when it has no room under its cap.

## Benchmark

Five detectors (QBER threshold, XGBoost, temporal XGBoost, LSTM, Isolation Forest) trained once
and tested under changed noise, distance and attacks. Needs the `ml` extra
(`pip install -e ".[ml]"`).

```bash
python -m qkd_bench.benchmark generate --out data/bench_v1 --jobs 8   # about 1 hour on 8 cores
python -m qkd_bench.benchmark evaluate --data data/bench_v1 --out benchmark_results
```

Results: [`benchmark_results/notes.md`](benchmark_results/notes.md).

## Tests, license, authors

`pytest -q` checks every module against a closed-form expectation.

MIT license. Parts of the code are adapted from SeQUeNCe; see `THIRD_PARTY_NOTICES.md`.

Can Emir Bora, Göksel Deniz Çelik, Boğaziçi University. Advisor: Prof. Dr. Fatih Alagöz.
