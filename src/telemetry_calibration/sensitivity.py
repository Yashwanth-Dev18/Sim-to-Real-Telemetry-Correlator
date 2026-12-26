"""Replay baseline recordings and probe one parameter at a time."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from vehicle_sim.tires import axle_forces

from .alignment import read_log
from .experiments import clean_signals
from .metrics import CHANNELS, compare
from .plant_adapter import CONTROL, Experiment, NOMINAL, run

PARAMETERS = ("mass", "Cf", "Cr", "mu")
UNITS = ("rad/s", "m/s^2", "m/s^2", "m/s")


def replay(folder):
    """Reconstruct the initial state and inputs without accessing scoring files."""
    raw = Path("outputs/sensors")/folder.name/"raw"
    case = Experiment(**json.loads((raw/"manifest.json").read_text())["experiment"])
    if case.profile != "step_steering":
        raise ValueError("Only calibration steps are allowed")
    controls, gaps = read_log(raw/"controls.csv", "time_s", CONTROL, case.dt_s)
    if gaps or abs(controls.time_s.iloc[0]) > 1e-9:
        raise ValueError("Replay needs the full control history")
    t, x, u, _ = run(case, controls=controls[list(CONTROL)].to_numpy())
    table = pd.read_csv(folder/"aligned.csv")
    return compare(table, t, clean_signals(x, u, NOMINAL))


def probe(speed, angle):
    """Isolate parameter effects with identical inputs and initial states."""
    case = Experiment("step_steering", angle, (0., 0., 0., speed, 0., 0.), 8., .01)
    controls = np.zeros((801, 3))
    if angle:
        controls[100:, 2] = np.deg2rad(angle)
    else:
        controls[100:300, 0] = .6
        controls[500:700, 1] = .5
    t, x, u, _ = run(case, controls=controls)
    base = clean_signals(x, u, NOMINAL)
    forces = np.array([axle_forces(s, c, NOMINAL) for s, c in zip(x, u, strict=True)])
    front = np.hypot(*forces[:, :2].T)/(NOMINAL.mu*NOMINAL.Fzf)
    rear = np.hypot(*forces[:, 2:].T)/(NOMINAL.mu*NOMINAL.Fzr)
    grip = pd.DataFrame(dict(speed_mps=speed, angle_deg=angle, time_s=t,
                             front=front, rear=rear))
    rows = []
    for name in PARAMETERS:
        for change in (-10, 10):
            value = getattr(NOMINAL, name)*(1+change/100)
            candidate = replace(NOMINAL, **{name: value})
            _, states, _, _ = run(case, candidate, controls)
            signals = clean_signals(states, u, candidate)
            for channel in CHANNELS:
                delta = signals[channel] - base[channel]
                rows.append(dict(speed_mps=speed, angle_deg=angle, parameter=name,
                                 change_pct=change, channel=channel,
                                 rms_change=np.sqrt(np.mean(delta**2))))
    return pd.DataFrame(rows), grip


def plot_residuals(errors, path):
    fig = Figure(figsize=(11, 9), layout="constrained")
    axes = fig.subplots(5, 1, sharex=True)
    axes[0].step(errors.time_s, np.rad2deg(errors.delta_rad), where="post")
    axes[0].set_ylabel("Steer (deg)")
    for ax, key, unit in zip(axes[1:], CHANNELS, UNITS, strict=True):
        ax.axhline(0, color="grey", lw=.8)
        ax.plot(errors.time_s, errors[key], "." if key == CHANNELS[-1] else "-")
        ax.set_ylabel(key.split("_")[0] + " (" + unit + ")")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Recorded steering and signed residuals (measured - nominal)")
    fig.savefig(path, dpi=135)


def plot_sweep(results, grip, out):
    fig = Figure(figsize=(12, 8), layout="constrained")
    axes = fig.subplots(2, 2).flat
    for ax, key, unit in zip(axes, CHANNELS, UNITS, strict=True):
        group = results[results.channel == key]
        data = group.pivot_table(index=["speed_mps", "angle_deg"],
                                 columns="parameter", values="rms_change")
        data[list(PARAMETERS)].plot.bar(ax=ax, rot=0, legend=False)
        ax.set_title(key)
        ax.set_ylabel(f"RMS change ({unit})")
        ax.set_xlabel("(speed in m/s, steering in degrees)")
    fig.axes[0].legend()
    fig.suptitle("Mean response magnitude for -10% and +10% parameter changes")
    fig.savefig(out/"sensitivity.png", dpi=135)

    fig = Figure(figsize=(12, 6), layout="constrained")
    groups = grip.groupby(["speed_mps", "angle_deg"])
    for ax, ((speed, angle), data) in zip(fig.subplots(2, 3).flat, groups, strict=True):
        ax.plot(data.time_s, data.front, label="Front")
        ax.plot(data.time_s, data.rear, label="Rear")
        ax.axhline(1, color="black", ls="--", lw=.8)
        ax.set(ylim=(-.02, 1.08), title=f"{speed} m/s, {angle} deg", xlabel="Time (s)")
    fig.axes[0].legend()
    fig.suptitle("Nominal axle force / available grip")
    fig.savefig(out/"utilization.png", dpi=135)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    out = Path("outputs/diagnostics")
    out.mkdir(parents=True, exist_ok=True)
    scores = []
    for folder in parser.parse_args().runs:
        stats, errors = replay(folder)
        scores.append(stats.assign(run=folder.name))
        errors.to_csv(out/f"{folder.name}_residuals.csv", index=False)
        plot_residuals(errors, out/f"{folder.name}_residuals.png")
    summary = pd.concat(scores, ignore_index=True)
    summary.to_csv(out/"metrics.csv", index=False)
    print(summary.to_string(index=False), flush=True)

    trials = [probe(v, a) for v in (15, 20) for a in (0, 2, 6)]
    results, grip = [pd.concat(parts, ignore_index=True) for parts in zip(*trials)]
    results.to_csv(out/"sensitivity.csv", index=False)
    grip.to_csv(out/"utilization.csv", index=False)
    plot_sweep(results, grip, out)
    print(grip.groupby(["speed_mps", "angle_deg"])[["front", "rear"]].max())


if __name__ == "__main__":
    main()
