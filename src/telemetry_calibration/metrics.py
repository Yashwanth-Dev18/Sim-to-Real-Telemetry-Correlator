"""Compare measurements with predictions on matched, valid timestamps."""
import numpy as np
import pandas as pd

from .filters import lowpass
from .processing import IMU

GPS = "ground_speed_mps"
CHANNELS = (*IMU, GPS)


def metrics(measured, predicted):
    """Residuals are observation minus prediction, in the channel's SI unit."""
    y, model = np.asarray(measured, float), np.asarray(predicted, float)
    if y.ndim != 1 or y.shape != model.shape or not len(y):
        raise ValueError("Expected matching, nonempty vectors")
    residual = y - model
    if not np.isfinite(residual).all():
        raise ValueError("Nonfinite comparison")
    span = np.ptp(y)
    rmse = np.sqrt(np.mean(residual**2))
    return residual, dict(samples=len(y), mean_error=residual.mean(),
                          mae=np.mean(abs(residual)), rmse=rmse,
                          nrmse_pct=100*rmse/span if span > 1e-12 else np.nan)


def compare(table, time, prediction):
    """Select overlap by timestamp and mirror the IMU gap pattern before filtering."""
    t = table.time_s.to_numpy()
    idx = np.searchsorted(np.round(time, 10), t.round(10))
    if (np.any(idx >= len(time)) or np.any(np.diff(idx) <= 0)
            or not np.allclose(time[idx], t, atol=1e-9, rtol=0)):
        raise ValueError("Measurements must match simulator ticks")
    rows = []
    errors = table[["time_s", "delta_rad", "throttle", "brake"]].copy()
    for channel in CHANNELS:
        model = prediction[channel][idx].copy()
        if channel == GPS:
            mask = table.gps_native.to_numpy()
        else:
            model[table[channel+"_corrected"].isna().to_numpy()] = np.nan
            model, interior = lowpass(model)
            mask = table.imu_usable.to_numpy() & interior
        residual, stats = metrics(table[channel].to_numpy()[mask], model[mask])
        rows.append(dict(channel=channel, **stats))
        errors[channel] = np.nan
        errors.loc[mask, channel] = residual
    return pd.DataFrame(rows), errors
