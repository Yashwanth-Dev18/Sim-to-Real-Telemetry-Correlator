# Sim-to-Real Telemetry Correlator

This project investigates how accurately vehicle parameters can be recovered
from synthetic telemetry. It builds on the
[Real-Time Vehicle Dynamics Simulator](https://github.com/Yashwanth-Dev18/Realtime-Vehicle-Dynamics-Simulator),
which calculates vehicle motion from throttle, brake and steering commands.

The project records driver commands, verifies replay and generates synthetic sensor logs. Replaying
the same inputs makes it possible to isolate the effect of changing vehicle
parameters. The replay check verifies reproducibility within the simulator.
It does not establish accuracy against physical vehicle measurements.

## Run the replay check

With Python 3.11 and Git installed, run these commands from the repository
root in Windows PowerShell. The installation uses the
[pinned simulator revision](https://github.com/Yashwanth-Dev18/Realtime-Vehicle-Dynamics-Simulator/commit/e06540f26bd4dba0d9ce5ce69e96878c525924be)
specified in [pyproject.toml](pyproject.toml). No separate checkout is required.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m telemetry_calibration.cli
```

## Steering experiment

The [default configuration](configs/step.toml) starts the vehicle at
20 m/s and applies a 2-degree left steering step at 1 s. The simulator
uses fixed-step RK4 with tire force saturation. An eight-second run at
100 Hz produces 800 intervals and 801 samples, including both endpoints.

Each command applies from its timestamp until the next sample. The command
at 1.00 s first affects the state at 1.01 s. The final row records the
endpoint without advancing the simulation.

| Generated file | Contents |
|---|---|
| `outputs/step/controls.csv` | Simulation time in seconds, throttle and brake fractions, steering angle in radians |
| `outputs/step/manifest.json` | Initial state, state and control order, vehicle parameters, solver settings and simulator commit |

The replay check reloads the CSV and requires exact agreement of timestamps,
commands and all six vehicle states. Positive lateral velocity points left
and positive yaw is counterclockwise.

## Run the tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Generate synthetic sensor logs

Run from the repository root after installation. Use a distinct integer
seed for each independent realization. Existing runs are protected from
overwrite. To reproduce a seed, select a separate output directory.

```powershell
.\.venv\Scripts\python.exe -m telemetry_calibration.experiments --seed 101
.\.venv\Scripts\python.exe -m telemetry_calibration.experiments --seed 102
.\.venv\Scripts\python.exe -m telemetry_calibration.experiments --seed 101 --output outputs/repeat
```

Each folder under `outputs/sensors/` separates observations from scoring
data. Use only `raw/` for ingestion. For exact command replay, use
`np.loadtxt(path, delimiter=",", skiprows=1)` on the controls file.

| File | Sampling and units |
|---|---|
| raw/controls.csv | 100 Hz simulation time (s), throttle and brake fractions, steering (rad) |
| raw/imu.csv | 100 Hz arrival time (s), duplicated steering (rad), yaw rate (rad/s), body accelerations (m/s^2) |
| raw/gps.csv | 10 Hz arrival time (s) and horizontal ground speed (m/s) |
| raw/manifest.json | Input profile, initial state, sampling, solver, seed and simulator revision |
| scoring/truth.csv | Clean state, acceleration and ground speed on the acquisition grid, with GPS ticks flagged |
| scoring/manifest.json | Reference parameters, delay and sensor error settings for independent checks |

The ideal reading at acquisition time t receives a bias, linear drift
and independent Gaussian noise before rounding to the sensor resolution.
Yaw uses sigma 0.01 rad/s, bias 0.02 rad/s, drift 0.002 rad/s per second
and resolution 0.001 rad/s. These are illustrative assumptions. Each
channel uses a separate random stream. A common 50 ms delay shifts
arrival timestamps once. The steering copy shares the IMU clock for
synchronization. It avoids confusing vehicle dynamics with logger lag.

Body accelerations include the rotating-frame terms. GPS speed uses
hypot(vx, vy), filtered before decimation with a fourth-order 4 Hz
Butterworth filter applied forward and backward. This offline model
uses future samples and can distort endpoints. Both clocks use simulated
seconds. The eight-second run includes 801 IMU and 81 GPS samples.


## Synchronize and filter telemetry

After generating a sensor run, use the project environment to run

```powershell
python -m telemetry_calibration.processing outputs/sensors/step_2deg_20mps_seed101
```

Supply additional run directories separated by spaces. The command reads
only the raw subdirectory of each step test. It refreshes derived files
under `outputs/processed/<run>/` and a separate `straight_fusion.csv`.

- `correlation.csv` compares the original and logged steering commands at
  10 ms increments within +/-200 ms. The highest normalized correlation
  estimates the common logger delay. Subtract it from both arrival clocks.
  Comparing steering to yaw here would include the vehicle response time.
  Flat, weak, tied and boundary peaks are rejected. This assumes a constant
  shared delay on the sampling grid.
- `aligned.csv` covers the common time interval at 100 Hz. Commands are
  held between ticks. GPS speed is interpolated for display. Only
  `gps_native` rows represent independent GPS observations. Missing
  intervals remain blank. Identical duplicates collapse and conflicting
  timestamps fail validation.
- IMU columns retain measured (`_raw`), bias and drift corrected
  (`_corrected`) and filtered (unsuffixed) readings in SI units.
  A second-order 5 Hz Butterworth filter runs forward and backward on
  each uninterrupted interval. This requires future data. Use
  `imu_usable` to exclude missing commands, gaps and 0.30 s of filter
  margin at each end of each IMU interval. The margin is a heuristic.
- `diagnostics.json` reports internal missing samples, delay, offsets,
  drift slopes, excluded ticks, quiet yaw standard deviation and peak
  absolute yaw rate before and after filtering.

A separate synthetic straight drive (seed 303) supplies drift estimates
by linear regression. Yaw and lateral acceleration should be zero on
the straight. Forward acceleration should be zero only during the
stationary calibration windows (before 1.9 s and from 32 s onward).
The step tests share those sensor characteristics. Each test re-estimates
yaw and lateral offsets from its first 0.8 s. The forward channel keeps
its independent calibration because coasting produces real deceleration.

The straight-drive demonstration integrates calibrated forward acceleration
at 100 Hz. A scalar Kalman filter adjusts speed only when a new 10 Hz GPS
fix arrives. Process variance per step is 0.0004 and GPS variance is 0.16,
both in squared m/s. The reported RMSE uses clean speed only for evaluation
at GPS ticks. This demonstration assumes level, forward straight driving.
The calibration uses the full recording, so this is an offline result.

## Baseline error and parameter sensitivity

Run after processing one or more synthetic steering recordings.

```powershell
python -m telemetry_calibration.sensitivity outputs/processed/step_2deg_20mps_seed101
```

Append more processed run directories to compare independent seeds.
Results are written to `outputs/diagnostics/`.

- `metrics.csv` compares the nominal simulator replay with processed
  measurements. Replay starts from the recorded initial state and uses
  every recorded control tick. Predicted IMU signals follow the same gap
  pattern and offline filter as measurements. GPS comparisons use only
  native fixes against instantaneous simulated ground speed. GPS sensor
  smoothing can therefore contribute to the residual.
- Each residual CSV and plot shows measured minus predicted values
  alongside steering. Blank entries are excluded from scoring.
  Mean signed error preserves direction. MAE averages absolute errors.
  RMSE is the square root of the mean squared error. Both use the channel
  unit (rad/s, m/s^2 or m/s). NRMSE divides RMSE by the observed range
  on the same samples and multiplies by 100. A range at or below 1e-12
  yields a blank percentage. Small or noisy ranges can skew comparisons.
- `sensitivity.csv` records separate -10% and +10% changes to mass,
  front and rear axle cornering stiffness and friction coefficient.
  Each entry is the RMS difference from the nominal simulated response
  over eight seconds at 100 Hz. The plot averages the two magnitudes.
  Compare bars within a channel because their units differ.
- `utilization.csv` and its plot show nominal combined axle force divided
  by the available friction force (mu times static axle load). A value
  of one means the axle has reached its limit.

The sweep is independent of the sensor recordings. It uses initial speeds
of 15 and 20 m/s. Straight runs apply 60% throttle from 1 to 3 s and
50% braking from 5 to 7 s. Coasting turns apply a 2 or 6 degree step
at 1 s. The straight runs isolate longitudinal mass effects. In the
2 degree runs, changing friction has zero effect on yaw rate. For the
6 degree step, the mean RMS yaw response to friction rises from 0.00059
rad/s at 15 m/s to 0.01732 rad/s at 20 m/s. Both axles reach their
limits in the faster run. This supports using small steps for stiffness
and the faster large step for grip. Sensitivity alone cannot establish
that the parameters can be estimated uniquely.

## Estimate tire parameters from synthetic telemetry

From the repository root, run

```powershell
python -m telemetry_calibration.calibration
```

The command reuses existing step logs and generates missing ones. It
processes each recording once before fitting. Only the recorded controls,
initial state, measured yaw rate, ground speed and validity masks enter
the objective. Mass remains 1500 kg. The nominal simulator stays fixed.

1. Estimate front and rear axle stiffness together from 2 degree steps
   at 20 and 15 m/s. Bounds are 40,000 to 120,000 N/rad per axle.
   Start at (80,000, 80,000) and (60,000, 90,000) N/rad.
2. Keep the selected stiffnesses fixed. Estimate friction from a 6 degree
   step at 20 m/s with bounds 0.4 to 1.2 and starts 0.9 and 0.6.
   Count grip-limited ticks at each start. Reject inactive starts,
   failed solves and locally rank-deficient fits in the selection.

SciPy trust-region reflective least squares minimizes half the sum of
squared residuals. Parameter scales are 80,000 N/rad and 0.9 for grip.
For each channel in each run, divide measured minus predicted samples
by the assumed noise standard deviation and the square root of the
valid sample count. This gives equal weight to mean squared standardized
errors across channels despite different sampling rates. The yaw scale
is 0.003 rad/s from filtered straight-line scatter. GPS uses 0.4 m/s.
Predicted yaw receives the same offline filter. Speed uses native GPS
ticks only. Filtering correlates adjacent errors, so these weights are
an approximation.

### Calibration results

| Seeds (20 m/s, 15 m/s, large step) | Cf (N/rad) | Cr (N/rad) | Grip |
|---|---:|---:|---:|
| 101, 201, 301 | 66,437 | 71,997 | 0.748967 |
| 102, 202, 302 | 68,163 | 73,638 | 0.748362 |
| Mean | 67,300 | 72,818 | 0.748664 |

Both groups share a straight-line sensor calibration. Two independent
step-noise realizations give a preliminary indication of variability.
Performance on other maneuvers still requires separate evaluation.

Under `outputs/calibration/`, each `fit_*.json` records bounds, starting
points, scaled Jacobian singular values, active bounds, cost, optimality
and termination reasons. Evaluation history includes finite-difference
probes and rejected trials. Its length can exceed SciPy's reported
`nfev`. Neither count represents accepted iterations. The lowest-cost
eligible start wins each stage. `estimates.csv` and `spread.csv` summarize
the fits. `candidate.json` contains the mean parameter set, simulator
revision, sensor calibration, weights and environment versions.

## Held-out synthetic validation

After calibration, run the following from the project root.

```powershell
python -m telemetry_calibration.validation
python -m pytest -q
```

The evaluator saves the candidate, sensor correction coefficients, source
fingerprints and test cases in `outputs/validation/frozen.json` before
generating measurements. Changed settings require a separate directory
via `--output`. The two eight-second maneuvers start at 20 m/s.

- Double lane change (seed 401) uses two opposing 3 degree steering cycles.
- Braking in a turn (seed 402) applies 6 degrees at 1 s and 60% braking at 2 s.

Each model replays identical commands from the same initial state.
Both use the same measured timestamps and masks, with 741 usable IMU
samples and 81 native speed fixes per maneuver. Positive improvement
means the error decreased. The percentage is 100 times one minus the
candidate error divided by baseline error. Near-zero baselines leave
the percentage undefined.

| Maneuver | Channel | Baseline RMSE | Candidate RMSE | Reduction |
|---|---|---:|---:|---:|
| Lane change | Yaw rate (rad/s) | 0.012370 | 0.002984 | 75.88% |
| Lane change | Lateral acceleration (m/s^2) | 0.234659 | 0.024988 | 89.35% |
| Lane change | Forward acceleration (m/s^2) | 0.016170 | 0.014811 | 8.40% |
| Lane change | Ground speed (m/s) | 0.359202 | 0.357283 | 0.53% |
| Braking in a turn | Yaw rate (rad/s) | 0.041774 | 0.003445 | 91.75% |
| Braking in a turn | Lateral acceleration (m/s^2) | 0.787342 | 0.021860 | 97.22% |
| Braking in a turn | Forward acceleration (m/s^2) | 0.710576 | 0.018813 | 97.35% |
| Braking in a turn | Ground speed (m/s) | 0.816591 | 0.364928 | 55.31% |

See `scores.csv` in the validation directory for MAE, RMSE, signed mean
error, normalized RMSE and changes. Each maneuver directory contains
the recording, aligned measurements, predictions and signed residuals.
Separate clean scores compare unfiltered predictions against all 801
simulated samples after measured scoring. For lane-change speed the
clean baseline RMSE was only 0.02134 m/s, far below the simulated GPS
noise scale of 0.4 m/s. The small measured speed gain should be interpreted
cautiously. Each maneuver uses one noise realization and both models
share the same equations as the synthetic reference. These results
cannot establish physical vehicle accuracy.
