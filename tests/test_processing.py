import numpy as np
import pandas as pd
from pathlib import Path
import pytest

from telemetry_calibration import alignment, filters, processing
from telemetry_calibration.experiments import Experiment, generate


@pytest.mark.parametrize("delay", [-.07, 0, .05])
def test_command_delay(delay):
    t = np.arange(301)/100
    command = (t >= 1).astype(float)
    duplicate = command + np.random.default_rng(42).normal(0, .001, len(t))
    assert alignment.delay_curve(t, command, t+delay, duplicate)[0] == pytest.approx(delay)
    with pytest.raises(ValueError):
        alignment.delay_curve(t, command, t, np.zeros_like(t))


def test_ingestion(tmp_path):
    path = tmp_path/"data.csv"
    path.write_text("t,v\n2,3\n0,1\n0,1\n")
    data, missing = alignment.read_log(path, "t", ["v"], 1.)
    assert missing == 1 and list(data.v) == [1, 3]
    path.write_text("t,v\n0,1\n0,2\n")
    with pytest.raises(ValueError):
        alignment.read_log(path, "t", ["v"], 1.)


def test_filter_and_gap():
    t = np.arange(501)/100
    slow = np.sin(2*np.pi*t)
    noisy = slow + np.sin(40*np.pi*t)
    result, valid = filters.lowpass(noisy)
    np.testing.assert_allclose(result[valid], slow[valid], atol=.01)
    assert not valid[:30].any() and not valid[-30:].any()
    result, valid = filters.lowpass(np.r_[np.zeros(100), np.nan, np.ones(100)])
    assert np.isnan(result[100]) and not valid[70:131].any()
    np.testing.assert_allclose(result[:100], 0)
    np.testing.assert_allclose(result[101:], 1)


def test_straight_and_fusion():
    coefficients, demo, errors = processing.straight_demo()
    assert coefficients["yaw_rate_radps"][0] == pytest.approx(.002, abs=.0001)
    assert errors["fused"] < errors["gps"]
    assert demo.gps_mps.count() == 351
    speed = filters.fuse_speed(np.ones(4), np.array([1., np.nan, np.nan, 2.]))
    np.testing.assert_allclose(speed[:3], [1, 1.01, 1.02])
    assert 1.03 < speed[-1] < 2


def test_process_with_gaps(tmp_path):
    raw = generate(Experiment.load(Path("configs/step.toml")), 101, tmp_path)/"raw"
    for filename, row in [("imu.csv", 350), ("gps.csv", 40)]:
        path = raw/filename
        pd.read_csv(path).drop(row).to_csv(path, index=False)
    before = {p: p.read_bytes() for p in raw.iterdir()}
    raw = raw.rename(tmp_path/"isolated")
    table, _, report = processing.process(raw, {k: (0, 0) for k in processing.IMU})
    assert report["delay_s"] == pytest.approx(.05)
    assert report["missing"] == dict(controls=0, imu=1, gps=1)
    assert table.gps_native.sum() == 80
    assert np.isnan(table.yaw_rate_radps[350])
    assert not table.imu_usable[320:381].any()
    assert table.ground_speed_mps[391:410].isna().all()
    assert all((raw/p.name).read_bytes() == data for p, data in before.items())
