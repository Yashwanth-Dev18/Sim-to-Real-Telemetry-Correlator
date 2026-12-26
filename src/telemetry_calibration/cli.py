"""Run the nominal step and verify replay from the saved controls."""
from dataclasses import asdict
from importlib.metadata import distribution
import json
from pathlib import Path

import numpy as np

from .plant_adapter import CONTROL, STATE, Experiment, NOMINAL, run


def main():
    case = Experiment.load("configs/step.toml")
    t, x, u, _ = run(case)
    folder = Path("outputs/step")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "controls.csv"
    np.savetxt(path, np.column_stack((t, u)), delimiter=",", comments="",
               header=",".join(("time_s", *CONTROL)), fmt="%.17g")
    saved = np.loadtxt(path, delimiter=",", skiprows=1)
    np.testing.assert_array_equal(saved[:, 0], t)
    tr, xr, ur, _ = run(case, controls=saved[:, 1:])
    for a, b in ((t, tr), (x, xr), (u, ur)):
        np.testing.assert_array_equal(a, b)
    plant = distribution("realtime-vehicle-dynamics-simulator")
    sha = json.loads(plant.read_text("direct_url.json"))["vcs_info"]["commit_id"]
    manifest = dict(experiment=asdict(case), parameters=asdict(NOMINAL),
                    state_order=STATE, control_order=CONTROL, plant_commit=sha,
                    solver="rk4", saturated=True, paced=False, hold="zero-order")
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(f"Plant {sha}")
    print(f"{len(t)} samples, {len(t)-1} steps, peak yaw rate {x[:,5].max():.6f} rad/s")
    print(f"Exact CSV replay. Final state {x[-1]}")


if __name__ == "__main__":
    main()
