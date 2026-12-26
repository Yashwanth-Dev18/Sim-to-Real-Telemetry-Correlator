"""Align recorded step tests and demonstrate speed fusion separately."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from vehicle_sim.inputs import acceleration_coast_brake
from vehicle_sim.simulation import simulate

from . import alignment, filters, sensors
from .experiments import clean_signals
from .plant_adapter import NOMINAL, HELD_OUT

IMU = ("yaw_rate_radps", "ay_mps2", "ax_mps2")
COMMANDS = ("throttle", "brake", "delta_rad")


def straight_demo():
    """Use a separate straight test with stationary windows at both ends."""
    def profile(t):
        return np.zeros(3) if t < 2 else acceleration_coast_brake(t-2)

    t, x, u, _ = simulate(np.zeros(6), profile, NOMINAL, duration=35.)
    truth = clean_signals(x, u, NOMINAL)
    imu, gps = sensors.sample(t, truth, u[:, 2], seed=303)
    # This synthetic logger duplicates throttle because steering never changes.
    imu["sync_throttle"] = u[:, 0]
    delay, _ = alignment.delay_curve(t, u[:, 0], imu.arrival_s.to_numpy(),
                                     imu.sync_throttle.to_numpy())
    clock = imu.arrival_s.to_numpy() - delay
    stationary = (clock < 1.9) | (clock >= 32)
    coefficients = {}
    for key in IMU:
        zero = stationary if key == "ax_mps2" else np.ones(len(t), dtype=bool)
        values = imu[key].to_numpy()
        slope = filters.drift_slope(clock[zero], values[zero])
        _, offset = filters.correct(clock, values, zero, slope)
        coefficients[key] = (slope, offset)

    slope, offset = coefficients["ax_mps2"]
    ax = imu.ax_mps2.to_numpy() - slope*clock - offset
    fixes = np.full(len(t), np.nan)
    ticks = np.rint((gps.arrival_s.to_numpy()-delay)/.01).astype(int)
    fixes[ticks] = gps.ground_speed_mps
    fused = filters.fuse_speed(ax, fixes)
    demo = pd.DataFrame(dict(time_s=t, ax_mps2=ax, gps_mps=fixes, fused_mps=fused))
    # Evaluate only after estimation, at the same native timestamps.
    speed = truth["ground_speed_mps"][ticks]
    errors = {name: float(np.sqrt(np.mean((data[ticks]-speed)**2)))
              for name, data in [("gps", fixes), ("fused", fused)]}
    return coefficients, demo, errors


def process(raw, coefficients):
    """Read only the public raw directory. Return new tables and diagnostics."""
    manifest = json.loads((raw/"manifest.json").read_text(encoding="utf8"))
    case = manifest["experiment"]
    if (case["profile"] not in HELD_OUT | {"step_steering"} or any(case["initial_state"][4:])
            or (manifest["imu_hz"], manifest["gps_hz"], case["dt_s"]) != (100, 10, .01)):
        raise ValueError("Expected a straight start and standard recording clocks")
    controls, nc = alignment.read_log(raw/"controls.csv", "time_s", COMMANDS, .01)
    imu, ni = alignment.read_log(raw/"imu.csv", "arrival_s", ["sync_delta_rad", *IMU], .01)
    gps, ng = alignment.read_log(raw/"gps.csv", "arrival_s", ["ground_speed_mps"], .1)
    tc = controls.time_s.to_numpy()
    arrival = imu.arrival_s.to_numpy()
    delay, curve = alignment.delay_curve(tc, controls.delta_rad.to_numpy(),
                                         arrival, imu.sync_delta_rad.to_numpy())
    ti, tg = arrival-delay, gps.arrival_s.to_numpy()-delay
    start, end = max(tc[0], ti[0], tg[0]), min(tc[-1], ti[-1], tg[-1])
    t = np.arange(np.ceil(start*100-1e-7), np.floor(end*100+1e-7)+1)/100
    table = pd.DataFrame({"time_s": t})
    for key in COMMANDS:
        table[key] = alignment.sample(tc, controls[key], t, .01, hold=True)
    quiet = t < .8
    if not quiet.any() or (table.delta_rad[quiet] != 0).any():
        raise ValueError("Missing straight baseline")
    table["ground_speed_mps"] = alignment.sample(tg, gps.ground_speed_mps, t, .1)
    table["gps_native"] = np.isin(t, tg.round(10))
    report = dict(delay_s=delay, missing=dict(controls=nc, imu=ni, gps=ng))
    usable = table[list(COMMANDS)].notna().all(axis=1).to_numpy(copy=True)
    for key in IMU:
        measured = alignment.sample(ti, imu[key], t, .01)
        slope, offset = coefficients[key]
        if key == "ax_mps2":
            # Coasting includes drag and rolling resistance.
            corrected = measured - slope*t - offset
        else:
            corrected, offset = filters.correct(t, measured, quiet, slope)
        filtered, interior = filters.lowpass(corrected)
        usable &= interior
        table[key+"_raw"] = measured
        table[key+"_corrected"] = corrected
        table[key] = filtered
        report[key] = dict(offset=offset, slope=slope)
    if not usable.any():
        raise ValueError("No usable filter interior")
    table["imu_usable"] = usable
    yaw = table.yaw_rate_radps_corrected.to_numpy()
    smooth = table.yaw_rate_radps.to_numpy()
    report["yaw_quiet_std_before_after"] = [
        float(np.std(v[quiet & usable])) for v in (yaw, smooth)
    ] if (quiet & usable).sum() >= 2 else None
    report["yaw_peak_before_after"] = [float(np.max(abs(v[usable]))) for v in (yaw, smooth)]
    report["excluded_ticks"] = int((~usable).sum())
    return table, curve, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="+")
    args = parser.parse_args()
    root = Path("outputs/processed")
    root.mkdir(parents=True, exist_ok=True)
    coefficients, demo, errors = straight_demo()
    demo.to_csv(root/"straight_fusion.csv", index=False)
    print("Straight speed RMSE (m/s)", errors)
    for run in args.run:
        table, curve, report = process(run/"raw", coefficients)
        folder = root/run.name
        folder.mkdir(exist_ok=True)
        table.to_csv(folder/"aligned.csv", index=False)
        curve.to_csv(folder/"correlation.csv", index=False)
        (folder/"diagnostics.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        print(folder, report)


if __name__ == "__main__":
    main()
