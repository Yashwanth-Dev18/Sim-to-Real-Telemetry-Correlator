"""Offline filtering and straight-line scalar speed estimation."""
import numpy as np
from scipy.signal import butter, sosfiltfilt


def lowpass(values, fs=100, cutoff=5):
    """Do not filter across missing intervals. Flag 0.3 s at each edge."""
    sos = butter(2, cutoff, fs=fs, output="sos")
    out = np.full(len(values), np.nan)
    interior = np.zeros(len(values), dtype=bool)
    valid = np.flatnonzero(np.isfinite(values))
    margin = int(np.ceil(1.5 * fs / cutoff))
    for segment in np.split(valid, np.where(np.diff(valid) > 1)[0]+1):
        if segment.size <= 9:
            continue
        out[segment] = sosfiltfilt(sos, np.asarray(values)[segment])
        interior[segment[margin:-margin]] = True
    return out, interior


def drift_slope(t, gyro):
    """Estimate linear drift from a dedicated straight, zero-yaw recording."""
    if np.ptp(t) < 5:
        raise ValueError("Use a longer straight recording for drift")
    return float(np.polyfit(t, gyro, 1)[0])


def correct(t, values, quiet, slope):
    mask = quiet & np.isfinite(values)
    if mask.sum() < 20:
        raise ValueError("Insufficient zero-response samples")
    detrended = values - slope*t
    offset = float(np.mean(detrended[mask]))
    return detrended - offset, offset


def fuse_speed(ax, fixes, dt=.01, q=.0004, r=.16):
    """Predict from gravity-compensated forward acceleration. NaN means no fix."""
    if len(ax) != len(fixes) or not np.isfinite(fixes[0]) or not np.isfinite(ax).all():
        raise ValueError("Need aligned acceleration and an initial GPS fix")
    speed = np.empty(len(ax))
    speed[0], variance = fixes[0], r
    for i in range(1, len(ax)):
        speed[i] = speed[i-1] + dt*ax[i-1]
        variance += q
        if np.isfinite(fixes[i]):
            gain = variance / (variance + r)
            speed[i] += gain*(fixes[i]-speed[i])
            variance *= 1-gain
    return speed
