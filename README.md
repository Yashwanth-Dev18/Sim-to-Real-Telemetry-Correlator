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

