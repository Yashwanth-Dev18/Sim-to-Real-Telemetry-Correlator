"""Read immutable SI logs and recover a common logger delay from recorded commands."""
import numpy as np
import pandas as pd


def read_log(path, clock, columns, period):
    """Project onto permitted channels and count missing native samples."""
    frame = pd.read_csv(path, usecols=[clock, *columns], dtype=str).astype(float)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"Nonfinite samples in {path}")
    frame = frame.drop_duplicates().sort_values(clock).reset_index(drop=True)
    if len(frame) < 2 or frame[clock].duplicated().any():
        raise ValueError(f"Missing or conflicting timestamps in {path}")
    steps = np.diff(frame[clock]) / period
    if not np.allclose(steps, np.rint(steps), atol=1e-6, rtol=0) or min(steps) < .5:
        raise ValueError(f"Unexpected sampling grid in {path}")
    return frame, int(np.rint(steps - 1).sum())


def sample(t, y, grid, period, *, hold=False):
    """Linear interpolation or command hold, leaving gaps and extrapolation as NaN."""
    t, y, grid = (np.round(np.asarray(t), 10), np.asarray(y), np.round(grid, 10))
    i = np.clip(np.searchsorted(t, grid, side="right") - 1, 0, len(t)-1)
    right = np.minimum(i+1, len(t)-1)
    valid = (grid >= t[0]) & (grid <= t[-1])
    if hold:
        valid &= grid - t[i] < period - 1e-10
        result = y[i]
    else:
        valid &= (grid == t[i]) | (t[right] - t[i] <= 1.01*period)
        result = np.interp(grid, t, y)
    return np.where(valid, result, np.nan)


def delay_curve(t, command, arrival, duplicate, dt=.01, bound=.2):
    """Normalized cross-correlation with pairwise masking on a fixed common grid."""
    radius = int(round(bound/dt))
    grid = np.arange(round((t[-1]-t[0])/dt)+1)*dt + t[0]
    ref = sample(t, command, grid, dt, hold=True)
    scores = []
    for lag in np.arange(-radius, radius+1)*dt:
        shifted = sample(arrival, duplicate, grid+lag, dt, hold=True)
        ok = np.isfinite(ref) & np.isfinite(shifted)
        a, b = ref[ok], shifted[ok]
        if len(a) < max(3, len(grid)//2) or min(a.std(), b.std()) < 1e-10:
            scores.append((lag, np.nan))
        else:
            scores.append((lag, np.corrcoef(a, b)[0, 1]))
    curve = pd.DataFrame(scores, columns=["lag_s", "correlation"])
    peak = curve.correlation.max()
    best = curve.loc[np.isclose(curve.correlation, peak, atol=1e-10, rtol=0)]
    if len(best) != 1 or peak < .8 or abs(best.lag_s.iloc[0]) >= bound:
        raise ValueError("Flat, ambiguous, weak or boundary sync peak")
    return float(best.lag_s.iloc[0]), curve
