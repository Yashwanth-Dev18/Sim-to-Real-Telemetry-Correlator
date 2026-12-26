"""Generate immutable synthetic logs and a separate scoring reference."""
import argparse
from dataclasses import asdict, replace
from importlib.metadata import distribution
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from vehicle_sim.dynamics import vehicle_dynamics
from vehicle_sim.inputs import double_lane_change, braking_cornering

from .plant_adapter import CONTROL, STATE, Experiment, NOMINAL, run
from .sensors import CHANNELS, sample


def clean_signals(x, u, parameters):
    """Convert body-frame derivatives to physical accelerations at each tick."""
    dx = np.array([vehicle_dynamics(s, cmd, parameters) for s, cmd in zip(x, u, strict=True)])
    vx, vy, r = x[:, 3:].T
    return dict(yaw_rate_radps=r, ax_mps2=dx[:, 3] - r*vy,
                ay_mps2=dx[:, 4] + r*vx, ground_speed_mps=np.hypot(vx, vy))


def generate(case, seed, root=Path("outputs/sensors"), *, held_out=False):
    """Publish a complete run only after all tables have been written."""
    if seed < 0:
        raise ValueError("Use a nonnegative seed")
    root = Path(root)
    target = root / f"step_{case.steering_deg:g}deg_{case.initial_state[3]:g}mps_seed{seed}"
    commands = None
    if held_out:
        profiles = {"double_lane_change": double_lane_change, "braking_cornering": braking_cornering}
        profile = profiles[case.profile]
        ticks = np.arange(round(case.duration_s/case.dt_s)+1)*case.dt_s
        commands = np.array([profile(t, steering_deg=case.steering_deg) for t in ticks])
        target = root/"recording"
    if target.exists():
        raise FileExistsError(f"Preserving {target}. Choose a new seed or output root.")
    reference = replace(NOMINAL, Cf=68000., Cr=74000., mu=.75)
    t, x, u, _ = run(case, reference, commands)
    truth = clean_signals(x, u, reference)
    delay = .05
    imu, gps = sample(t, truth, u[:, 2], seed, delay_s=delay)
    controls = pd.DataFrame(u, columns=CONTROL)
    controls.insert(0, "time_s", t)
    scoring = pd.DataFrame(x, columns=STATE)
    scoring.insert(0, "acquisition_s", t)
    for name in ("ax_mps2", "ay_mps2", "ground_speed_mps"):
        scoring[name] = truth[name]
    scoring["gps_tick"] = np.arange(len(t)) % 10 == 0
    dist = distribution("realtime-vehicle-dynamics-simulator")
    sha = json.loads(dist.read_text("direct_url.json"))["vcs_info"]["commit_id"]
    manifest = dict(experiment=asdict(case), seed=seed, plant_commit=sha,
                    solver="rk4", saturated=True, paced=False, hold="zero-order",
                    imu_hz=100, gps_hz=10, state_order=STATE, control_order=CONTROL)
    audit = dict(parameters=asdict(reference), delay_s=delay,
                 channels={k: asdict(v) for k, v in CHANNELS.items()},
                 gps_filter="Butterworth order 4, 4 Hz, forward-backward at 100 Hz")
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "run"
        raw, private = stage / "raw", stage / "scoring"
        raw.mkdir(parents=True)
        private.mkdir()
        for table, file in [(controls, raw/"controls.csv"), (imu, raw/"imu.csv"),
                            (gps, raw/"gps.csv"), (scoring, private/"truth.csv")]:
            table.to_csv(file, index=False, float_format="%.17g")
        for folder, info in [(raw, manifest), (private, audit)]:
            (folder/"manifest.json").write_text(json.dumps(info, indent=2), encoding="utf8")
        stage.rename(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/step.toml"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/sensors"))
    args = parser.parse_args()
    try:
        folder = generate(Experiment.load(args.config), args.seed, args.output)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
    print("Saved", folder)


if __name__ == "__main__":
    main()
