from dataclasses import replace
from importlib.metadata import distribution
import json
import tomllib

import numpy as np
import pytest
import vehicle_sim
from pathlib import Path
import sys

from telemetry_calibration.plant_adapter import Experiment, NOMINAL, run


def test_installed_pin():
    dist = distribution("realtime-vehicle-dynamics-simulator")
    sha = json.loads(dist.read_text("direct_url.json"))["vcs_info"]["commit_id"]
    with open("pyproject.toml", "rb") as stream:
        deps = tomllib.load(stream)["project"]["dependencies"]
    assert len(sha) == 40 and any(dep.endswith("@" + sha) for dep in deps)
    assert Path(vehicle_sim.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())


def test_step_and_replay():
    case = Experiment.load("configs/step.toml")
    t, x, u, timing = run(case)
    np.testing.assert_array_equal(t, np.arange(801)*.01)
    assert x.shape == (801, 6) and u.shape == (801, 3)
    assert np.isfinite(x).all() and not timing["real_time_execution"]
    np.testing.assert_array_equal(x[0], [0, 0, 0, 20, 0, 0])
    np.testing.assert_equal(u[:, :2], 0.)
    np.testing.assert_equal(u[:100, 2], 0.)
    np.testing.assert_allclose(u[100:, 2], np.deg2rad(2))
    assert x[100, 0] > 0 and 0 < x[100, 3] < 20
    np.testing.assert_equal(x[100, [1, 2, 4, 5]], 0.)
    assert (x[101, [1, 2, 4, 5]] > 0).all()
    # Different profile settings must have no effect when replaying commands.
    replay = run(replace(case, steering_deg=-5), controls=u)
    np.testing.assert_array_equal(replay[1], x)
    np.testing.assert_array_equal(replay[2], u)
    with pytest.raises(ValueError):
        run(case, controls=u[:-1])


def test_candidate_is_independent():
    candidate = replace(NOMINAL, Cf=72000.)
    assert candidate.Cf == 72000 and NOMINAL.Cf == NOMINAL.Cr == 80000
    assert NOMINAL.mass == 1500 and NOMINAL.mu == .9
