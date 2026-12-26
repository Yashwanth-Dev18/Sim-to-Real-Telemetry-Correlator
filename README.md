# Sim-to-Real Telemetry Correlator

This project investigates how accurately vehicle parameters can be recovered
from synthetic telemetry. It builds on the
[Real-Time Vehicle Dynamics Simulator](https://github.com/Yashwanth-Dev18/Realtime-Vehicle-Dynamics-Simulator),
which calculates vehicle motion from throttle, brake and steering commands.

The current implementation records and replays driver commands. Replaying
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
