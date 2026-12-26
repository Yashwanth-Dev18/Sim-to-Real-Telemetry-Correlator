"""Bounded identification using frozen steering records and native GPS fixes."""
from dataclasses import dataclass, replace, asdict
from importlib.metadata import distribution, version
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from vehicle_sim.tires import axle_forces

from .alignment import read_log
from .filters import lowpass
from .plant_adapter import CONTROL, Experiment, NOMINAL, run

# Approximate post-filter yaw scatter and native GPS standard deviation.
YAW_SD, SPEED_SD = .003, .4
ROOT = Path("outputs/calibration")
STAGES = {
    "stiffness": (("Cf", "Cr"), (40000., 40000.), (120000., 120000.),
                  (80000., 80000.), [(80000., 80000.), (60000., 90000.)]),
    "grip": (("mu",), (.4,), (1.2,), (.9,), [(.9,), (.6,)]),
}


@dataclass(frozen=True)
class Record:
    case: Experiment
    commands: np.ndarray
    yaw: np.ndarray
    speed: np.ndarray
    imu_ok: np.ndarray
    gps_ok: np.ndarray

    def __post_init__(self):
        if self.case.profile != "step_steering":
            raise ValueError("Calibration accepts steering steps only")
        n = round(self.case.duration_s/self.case.dt_s)+1
        if self.commands.shape != (n, 3) or not np.isfinite(self.commands).all():
            raise ValueError("Incomplete controls")
        for signal, mask in [(self.yaw, self.imu_ok), (self.speed, self.gps_ok)]:
            if (signal.shape != (n,) or mask.shape != (n,) or not mask.any()
                    or not np.isfinite(signal[mask]).all()):
                raise ValueError("Invalid observations")
            signal.setflags(write=False)
            mask.setflags(write=False)
        self.commands.setflags(write=False)


def prepare(case, seed, coefficients):
    """Generate only missing logs. Restrict ingestion to public recorded channels."""
    from .experiments import generate
    from .processing import process

    name = f"step_{case.steering_deg:g}deg_{case.initial_state[3]:g}mps_seed{seed}"
    folder = Path("outputs/sensors")/name
    if not folder.exists():
        generate(case, seed)
    raw = folder/"raw"
    info = json.loads((raw/"manifest.json").read_text())
    if info["seed"] != seed or info["experiment"] != json.loads(json.dumps(asdict(case))):
        raise ValueError(f"Unexpected recording configuration in {name}")
    table, _, _ = process(raw, coefficients)
    controls, gaps = read_log(raw/"controls.csv", "time_s", CONTROL, case.dt_s)
    if (gaps or len(controls) != len(table)
            or not np.allclose(controls.time_s, table.time_s, atol=1e-9, rtol=0)
            or not np.isclose(table.time_s.iloc[0], 0)):
        raise ValueError("Calibration needs full replay coverage")
    return Record(case, controls[list(CONTROL)].to_numpy(), table.yaw_rate_radps.to_numpy(),
                  table.ground_speed_mps.to_numpy(), table.imu_usable.to_numpy(),
                  table.gps_native.to_numpy())


def residuals(parameters, records):
    """Stack errors per observation. Equalize channel and maneuver sample counts."""
    blocks = []
    for record in records:
        _, states, _, _ = run(record.case, parameters, record.commands)
        yaw = states[:, 5].copy()
        yaw[~np.isfinite(record.yaw)] = np.nan
        filtered, _ = lowpass(yaw)
        speed = np.hypot(states[:, 3], states[:, 4])
        for observed, predicted, mask, sd in (
            (record.yaw, filtered, record.imu_ok, YAW_SD),
            (record.speed, speed, record.gps_ok, SPEED_SD),
        ):
            blocks.append((observed[mask]-predicted[mask])/(sd*np.sqrt(mask.sum())))
    return np.concatenate(blocks)


def saturation(parameters, record):
    """Count nominal candidate ticks on the friction limit before grip fitting."""
    _, states, commands, _ = run(record.case, parameters, record.commands)
    forces = np.array([axle_forces(x, u, parameters) for x, u in zip(states, commands, strict=True)])
    front = np.hypot(*forces[:, :2].T)/(parameters.mu*parameters.Fzf)
    rear = np.hypot(*forces[:, 2:].T)/(parameters.mu*parameters.Fzr)
    return int(np.count_nonzero(np.maximum(front, rear) >= 1-1e-9))


def fit(stage, base, records):
    names, lower, upper, scale, starts = STAGES[stage]
    trials = []
    for start in starts:
        history = []

        def candidate(values):
            return replace(base, **dict(zip(names, values.tolist(), strict=True)))

        def objective(values):
            error = residuals(candidate(values), records)
            history.append(dict(values=values.tolist(), cost=float(error @ error / 2)))
            return error

        ticks = None
        if stage == "grip":
            ticks = sum(saturation(candidate(np.array(start)), row) for row in records)
        result = least_squares(objective, start, bounds=(lower, upper), x_scale=scale,
                               method="trf", max_nfev=50, ftol=1e-7, xtol=1e-7)
        singular = np.linalg.svd(result.jac*np.asarray(scale), compute_uv=False)
        trials.append(dict(start=start, values=result.x.tolist(), cost=float(result.cost),
                           success=bool(result.success), reason=result.message,
                           optimality=float(result.optimality), active_bounds=result.active_mask.tolist(),
                           scaled_singular_values=singular.tolist(), initial_limit_ticks=ticks,
                           nfev=int(result.nfev), objective_calls=len(history), evaluations=history))
    viable = [trial for trial in trials if trial["success"]
              and trial["scaled_singular_values"][-1] > 1e-8
              and trial["initial_limit_ticks"] != 0]
    if not viable:
        raise RuntimeError(f"No responsive converged {stage} fit. Inspect maneuver excitation.")
    best = min(viable, key=lambda item: item["cost"])
    return replace(base, **dict(zip(names, best["values"], strict=True))), dict(
        names=names, lower=lower, upper=upper, scale=scale, trials=trials,
        selected_start=best["start"], cost=best["cost"])


def main():
    from .processing import straight_demo

    ROOT.mkdir(parents=True, exist_ok=True)
    coefficients, _, _ = straight_demo()
    step = Experiment.load(Path("configs/step.toml"))
    slow = replace(step, initial_state=(0., 0., 0., 15., 0., 0.))
    hard = replace(step, steering_deg=6.)
    results = []
    for seed in (101, 102):
        seeds = [seed, seed+100, seed+200]
        fast_run, slow_run, turn = [prepare(case, s, coefficients)
                                    for case, s in zip((step, slow, hard), seeds, strict=True)]
        stiffness, first = fit("stiffness", NOMINAL, (fast_run, slow_run))
        print(seeds, "Cf, Cr", stiffness.Cf, stiffness.Cr, flush=True)
        fitted, second = fit("grip", stiffness, (turn,))
        print(seeds, "mu", fitted.mu, flush=True)
        report = dict(seeds=seeds, stiffness=first, grip=second)
        (ROOT/f"fit_{seed}.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        results.append(dict(seed=seed, Cf=fitted.Cf, Cr=fitted.Cr, mu=fitted.mu))
    estimates = pd.DataFrame(results).set_index("seed")
    estimates.to_csv(ROOT/"estimates.csv")
    spread = estimates.agg(["mean", "std", "min", "max"])
    spread.to_csv(ROOT/"spread.csv")
    print(spread)
    plant = distribution("realtime-vehicle-dynamics-simulator")
    revision = json.loads(plant.read_text("direct_url.json"))["vcs_info"]["commit_id"]
    result = dict(parameters=asdict(replace(NOMINAL, **estimates.mean().to_dict())),
                  aggregation="mean of two independent step-test seed groups",
                  plant_commit=revision, python=platform.python_version(),
                  packages={key: version(key) for key in ("numpy", "scipy", "pandas", "matplotlib")},
                  yaw_sd_radps=YAW_SD, speed_sd_mps=SPEED_SD, calibration=coefficients)
    (ROOT/"candidate.json").write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
