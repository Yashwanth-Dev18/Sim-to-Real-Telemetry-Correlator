import numpy as np
import pandas as pd
import pytest

from telemetry_calibration.metrics import compare, metrics, CHANNELS
from telemetry_calibration.sensitivity import probe, NOMINAL


def test_metric_sign_scale_and_guards():
    errors, stats = metrics([1, 5], [2, 2])
    np.testing.assert_array_equal(errors, [-1, 3])
    assert stats["mean_error"] == 1
    assert stats["mae"] == 2
    assert stats["rmse"] == pytest.approx(np.sqrt(5))
    assert stats["nrmse_pct"] == pytest.approx(25*np.sqrt(5))
    assert np.isnan(metrics([1, 1], [1, 1])[1]["nrmse_pct"])
    for bad in ([], [1], [1, np.nan]):
        with pytest.raises(ValueError):
            metrics([1, 2], bad)


def test_native_samples_and_overlap():
    t = np.arange(201)/100
    table = pd.DataFrame(dict(time_s=t[10:], delta_rad=0., throttle=0., brake=0.,
                              gps_native=np.arange(191)%10 == 0, imu_usable=True))
    for channel in CHANNELS:
        table[channel] = 1.
        table[channel+"_corrected"] = 1.
    table.loc[~table.gps_native, "ground_speed_mps"] = 500.
    signals = {name: np.ones_like(t) for name in CHANNELS}
    scores, errors = compare(table, t, signals)
    assert list(scores.samples) == [131, 131, 131, 20]
    assert scores.rmse.max() < 1e-12
    assert errors.ground_speed_mps.isna().sum() == 171
    with pytest.raises(ValueError):
        compare(table, t+.001, signals)


@pytest.mark.parametrize("angle", [2, 6])
def test_grip_activation(angle):
    before = vars(NOMINAL).copy()
    results, grip = probe(20, angle)
    assert vars(NOMINAL) == before
    assert len(results) == 32 and np.isfinite(results.rms_change).all()
    assert grip[["front", "rear"]].max().max() <= 1+1e-12
    yaw = results.query("parameter == 'mu' and channel == 'yaw_rate_radps'")
    if angle == 2:
        assert yaw.rms_change.max() == 0
    else:
        assert yaw.rms_change.min() > 0
        assert grip.front.max() == pytest.approx(1)
