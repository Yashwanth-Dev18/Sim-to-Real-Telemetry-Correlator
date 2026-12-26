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
