from dataclasses import asdict, replace
from importlib.metadata import distribution
import json

import numpy as np
import pandas as pd
import pytest

from telemetry_calibration.plant_adapter import NOMINAL
from telemetry_calibration.validation import validate, score_pair


def test_regression_and_zero_baseline():
    before = pd.DataFrame(dict(channel=["a", "b"], samples=[3, 3], mae=[0., 2.], rmse=[0., 2.]))
    after = before.assign(rmse=[.1, 3.])
    scores = score_pair(before, after)
    assert np.isnan(scores.rmse_improvement_pct.iloc[0])
    assert scores.rmse_improvement_pct.iloc[1] == -50
    assert scores.rmse_regressed.all()
    with pytest.raises(ValueError):
        score_pair(before, after.assign(samples=4))


def test_frozen_validation(tmp_path):
    original = asdict(NOMINAL)
    plant = distribution("realtime-vehicle-dynamics-simulator")
    candidate = dict(parameters=asdict(replace(NOMINAL, Cf=72000., Cr=76000., mu=.8)),
                     plant_commit=json.loads(plant.read_text("direct_url.json"))["vcs_info"]["commit_id"],
                     calibration={key: [0., 0.] for key in ("yaw_rate_radps", "ay_mps2", "ax_mps2")})
    path = tmp_path/"candidate.json"
    path.write_text(json.dumps(candidate))
    root = tmp_path/"validation"
    first = validate(path, root)
    assert len(first) == 16
    assert set(first.samples) == {741, 81, 801}
    assert np.isfinite(first[["rmse_baseline", "rmse_candidate"]]).all().all()
    pd.testing.assert_frame_equal(first, validate(path, root))
    # Alter only a scoring copy in this test. Measured errors must be unaffected.
    truth = root/"double_lane_change"/"recording"/"scoring"/"truth.csv"
    frame = pd.read_csv(truth)
    frame["r_radps"] += 1.
    frame.to_csv(truth, index=False)
    changed = validate(path, root)
    sensor = first.reference == "sensor"
    pd.testing.assert_frame_equal(first[sensor], changed[sensor])
    assert not first[~sensor].equals(changed[~sensor])
    candidate["parameters"]["mu"] = .7
    path.write_text(json.dumps(candidate))
    with pytest.raises(ValueError, match="Frozen protocol"):
        validate(path, root)
    assert asdict(NOMINAL) == original
