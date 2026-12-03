# Modules

## What we wrote

| module | file | class | extends | what it models | parameters (name = default [unit]) | validated by |
|---|---|---|---|---|---|---|
| Decoy source | `src/qkd_bench/hardware.py` | `DecoyLightSource` | `LightSource` | Weak laser whose pulses get a random intensity class (signal/decoy/vacuum) and a Poisson photon number. | `source.frequency` = 1e9 [Hz]; `mu_signal` = 0.5, `mu_decoy` = 0.1, `mu_vacuum` = 0 [photons/pulse]; `p_signal` = 0.8, `p_decoy` = 0.15, `p_vacuum` = 0.05; `decoy_enabled` = true | exp3, exp4 |
| Detector | `src/qkd_bench/hardware.py` | `AfterpulsingDetector` | `Detector` | Single-photon detector with efficiency, Poisson dark counts, exact non-paralyzable dead time and afterpulsing. | `detector.efficiency` = 0.25; `dark_count_rate` = 1e3 [1/s per detector]; `dead_time_ns` = 10 [ns]; `time_resolution_ps` = 150 [ps]; `afterpulse_prob` = 0.02; `afterpulse_tau_ns` = 50 [ns] | exp5, exp6 |
| Receiver | `src/qkd_bench/hardware.py` | `BenchQSDetector` | `QSDetectorPolarization` | Polarization receiver (beam splitter + 2 detectors) that also measures injected noise photons with their own random stream. | (detector parameters) | exp7, exp8 |
| Quantum channel | `src/qkd_bench/channel.py` | `BenchChannel` | `QuantumChannel` | Fiber loss plus a seeded pipeline of effects (Eve before the loss, drift after it). | `link.distance_km` = 50 [km]; `attenuation_db_per_km` = 0.2 [dB/km] | exp3 |
| Polarization drift | `src/qkd_bench/noise.py` | `PolarizationDrift` | new | Time-varying fiber birefringence: rotations about the three Poincare axes, each offset + Ornstein-Uhlenbeck, optional periodic compensation. | `drift.theta_offset`/`phase_offset`/`chi_offset` = 0 [rad]; `*_sigma` = 0 [rad]; `*_tau_s` = 300 [s]; `diurnal_amplitude` = 0 [rad]; `tracking_period_s` = none [s] | exp2, exp2b |
| Raman noise | `src/qkd_bench/noise.py` | `RamanSource` | new (Entity) | Photons scattered from classical traffic in the same fiber, rate from launch power, distance, direction, filter and gate. | `raman.power_mw_mean` = 1 [mW]; `direction` = co; `beta_per_km_nm` = 1e-10 [1/(km nm)]; `filter_bw_nm` = 0.8 [nm]; `gate_fraction` = 0.1; `rate_per_mw` = none [photons/s/mW]; `jump_rate_per_hour` = 1; `jump_size` = 0.3; `power_fluct_frac` = 0.02 | exp7 |
| Noise injector | `src/qkd_bench/injector.py` | `NoisePhotonInjector` | new (Entity) | Delivers unpolarized photons to Bob's pulse slots at a per-window Poisson rate (base of Raman and jammer). | (rate set by subclass) | exp7, exp8 |
| Intercept-resend (A1) | `src/qkd_bench/attacks.py` | `InterceptResend` | new (channel effect) | Eve at Alice's output measures a fraction of pulses in a random basis and resends; fixed, scheduled or adaptive. | `intercept_resend.fraction` = 0.2; `policy` = fixed; `qber_cap` = 0.11; `margin` = 0.01; `min_fraction` = 0.02; `schedule.mode` = always | exp1, exp9 |
| Partial jamming (A2) | `src/qkd_bench/attacks.py` | `PartialJammer` | `NoisePhotonInjector` | Unpolarized photons at Bob, rate calibrated to a target QBER increase below the abort threshold; fixed, scheduled or adaptive. | `jammer.target_qber_increase` = 0.03; `policy` = fixed; `qber_cap` = 0.11; `margin` = 0.01; `min_increase` = 0.005 | exp8 |
| Loss DoS (A3) | `src/qkd_bench/attacks.py` | `LossAttack` | new (channel effect) | Extra channel loss in bursts (low-rate denial of service). | `loss_attack.extra_loss_db` = 3 [dB]; `schedule.mode` = periodic | unit tests |
| Faraday rotation (A4) | `src/qkd_bench/attacks.py` | `FaradayAttack` | new (channel effect) | Coherent polarization rotation imposed by Eve. | `faraday.rotation_rad` = 0.25 [rad]; `schedule.mode` = periodic | unit tests |
| Adversary | `src/qkd_bench/attacks.py` | `Adversary` | new | Shared state of all attacks: estimates natural QBER from disclosed windows and splits one QBER budget between adaptive attacks. | (from attack configs) | exp9 |
| BB84 + node | `src/qkd_bench/protocol.py` | `BenchBB84`, `BenchQKDNode` | `BB84`, `QKDNode` | SeQUeNCe's BB84 with the batch timing fixed, window schedule, isinstance dispatch, and per-slot click logging for both detectors. | `window.pulses_per_batch` = 100000; `batches_per_window` = 10; `macro_dt_s` = 1 [s]; `gap_ps` = auto [ps] | all |
| Telemetry | `src/qkd_bench/logger.py`, `features.py` | `PulseLogger`, `window_features` | new | Per-window count table [class, Alice basis, Bob basis, Alice bit, outcome], inter-click histogram, public QBER disclosure, features. | - | all |
| Timing | `src/qkd_bench/timing.py` | `WindowClock`, `ou_path`, `schedule_mask` | new | Window/batch schedule with an idle gap; OU processes; attack schedules. | `schedule.mode` / `period_s` / `duty` / `mean_on_s` / `mean_off_s` | exp2b, exp9 |
| Runner | `src/qkd_bench/simulation.py`, `runner.py` | `Link`, `run_many` | new | Builds a scenario, seeds every random stream by name, runs scenarios in parallel, writes the dataset. | `seed`; `name` | all |

## SeQUeNCe components we use unchanged

- `Timeline`, `Event`, `Process`, `Entity` (event-driven kernel)
- `Photon` and `FreeQuantumState` (we build photons with a fast constructor that sets the same attributes)
- `BeamSplitter` (polarization measurement in Bob's chosen basis)
- `ClassicalChannel`; `QuantumChannel` (for the unused reverse direction only)
- `Detector` and `QSDetectorPolarization` (as base classes: efficiency and dark-count logic come from `Detector`)
- `BB84`, `BB84Message`, `pair_bb84_protocols` (sifting and key bookkeeping; subclassed)
- `QKDNode` (subclassed)
- `Cascade` exists in SeQUeNCe and works, but is not in our pipeline.
