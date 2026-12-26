from dataclasses import replace

import numpy as np
import pytest

from telemetry_calibration.calibration import Record, fit, residuals, saturation, YAW_SD
from telemetry_calibration.filters import lowpass
from telemetry_calibration.plant_adapter import Experiment, NOMINAL, run


def synthetic(angle, parameters):
    case = Experiment("step_steering", angle, (0., 0., 0., 20., 0., 0.), 2., .01)
    t, x, u, _ = run(case, parameters)
    filtered, valid = lowpass(x[:, 5])
    return Record(case, u, filtered, np.hypot(x[:, 3], x[:, 4]),
                  valid, np.arange(len(t)) % 10 == 0)


def test_frozen_masks_and_weights():
    record = synthetic(2, NOMINAL)
    with pytest.raises(ValueError):
        record.commands[0, 0] = 1.
    with pytest.raises(ValueError):
        replace(record, case=replace(record.case, profile="double_lane_change"))
    with pytest.raises(ValueError):
        replace(record, gps_ok=np.zeros_like(record.gps_ok))
    speed = record.speed.copy()
    speed[~record.gps_ok] = 9999.
    changed = replace(record, yaw=record.yaw+YAW_SD, speed=speed)
    error = residuals(NOMINAL, [changed])
    assert len(error) == record.imu_ok.sum()+record.gps_ok.sum()
    assert np.linalg.norm(error) == pytest.approx(1.)
    assert np.all(error[:record.imu_ok.sum()] > 0)
    np.testing.assert_array_equal(error, residuals(NOMINAL, [changed]))


def test_noise_free_recovery():
    target = replace(NOMINAL, Cf=72000., Cr=76000., mu=.79)
    gentle = synthetic(2, target)
    hard = synthetic(6, target)
    assert saturation(NOMINAL, gentle) == 0
    assert saturation(NOMINAL, hard) > 0
    estimate, first = fit("stiffness", NOMINAL, [gentle])
    estimate, second = fit("grip", estimate, [hard])
    for key in ("Cf", "Cr", "mu"):
        assert getattr(estimate, key) == pytest.approx(getattr(target, key), rel=1e-4)
    for stage in (first, second):
        assert len(stage["trials"]) == 2
        assert stage["cost"] < 1e-7
        for trial in stage["trials"]:
            assert len(trial["evaluations"]) == trial["objective_calls"] >= trial["nfev"]
