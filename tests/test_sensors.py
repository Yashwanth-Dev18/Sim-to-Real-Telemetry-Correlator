import json

import numpy as np
import pandas as pd
import pytest

from telemetry_calibration.experiments import clean_signals, generate
from telemetry_calibration.plant_adapter import Experiment, NOMINAL, run
from telemetry_calibration.sensors import CHANNELS, Channel, sample


def test_noise_free_clock_and_antialiasing():
    t = np.arange(801)/100
    signals = {k: np.ones_like(t) for k in CHANNELS}
    clean = {k: Channel(0, 0, 0, 0) for k in CHANNELS}
    imu, gps = sample(t, signals, t, 3, channels=clean, delay_s=0)
    np.testing.assert_array_equal(imu.arrival_s, t)
    np.testing.assert_array_equal(gps.arrival_s, t[::10])
    np.testing.assert_allclose(imu.iloc[:, 2:], 1)
    np.testing.assert_allclose(gps.ground_speed_mps, 1)
    signals["ground_speed_mps"] += np.sin(2*np.pi*12*t)
    _, filtered = sample(t, signals, t, 3, channels=clean)
    np.testing.assert_allclose(filtered.ground_speed_mps[10:-10], 1, atol=.001)


def test_drift_uses_acquisition_time():
    t = np.arange(801)/100
    signals = {k: np.zeros_like(t) for k in CHANNELS}
    channels = dict(CHANNELS, yaw_rate_radps=Channel(0, .02, .002, 0))
    imu, _ = sample(t, signals, t, 2, channels=channels)
    np.testing.assert_allclose(imu.yaw_rate_radps, .02+.002*t)
    np.testing.assert_allclose(imu.arrival_s, t+.05)


def test_speed_and_acceleration():
    s = np.array([[0, 0, 0, 3., 4., .2]])
    y = clean_signals(s, np.zeros((1, 3)), NOMINAL)
    assert y["ground_speed_mps"][0] == 5
    assert y["ax_mps2"][0] == pytest.approx(-(.5*1.225*.3*2.2*9+.015*1500*9.81)/1500)


def test_runs(tmp_path):
    case = Experiment.load("configs/step.toml")
    a = generate(case, 101, tmp_path)
    b = generate(case, 101, tmp_path/"repeat")
    c = generate(case, 102, tmp_path)
    with pytest.raises(FileExistsError):
        generate(case, 101, tmp_path)
    for name in ("imu.csv", "gps.csv", "controls.csv"):
        saved = (a/"raw"/name).read_bytes()
        assert saved == (b/"raw"/name).read_bytes()
        assert (saved == (c/"raw"/name).read_bytes()) == (name == "controls.csv")
    assert (a/"scoring/truth.csv").read_bytes() == (c/"scoring/truth.csv").read_bytes()
    assert not {"parameters", "mu", "delay_s", "channels"} & json.loads(
        (a/"raw/manifest.json").read_text()).keys()
    def read(name):
        return pd.read_csv(a/"raw"/name, dtype=str).astype(float)
    imu, gps, u = read("imu.csv"), read("gps.csv"), read("controls.csv")
    assert list(imu) == ["arrival_s","sync_delta_rad","yaw_rate_radps","ax_mps2","ay_mps2"]
    assert list(gps) == ["arrival_s", "ground_speed_mps"]
    assert len(imu) == len(u) == 801 and len(gps) == 81
    np.testing.assert_allclose(imu.arrival_s, u.time_s+.05)
    np.testing.assert_allclose(gps.arrival_s, u.time_s[::10]+.05)
    np.testing.assert_array_equal(imu.sync_delta_rad, u.delta_rad)
    np.testing.assert_array_equal(u.iloc[:, 1:], run(case)[2])
    for key, channel in CHANNELS.items():
        values = (imu if key in imu else gps)[key].to_numpy()
        assert np.isfinite(values).all()
        counts = values / channel.quantum
        np.testing.assert_allclose(counts, np.rint(counts), atol=1e-10, rtol=0)
