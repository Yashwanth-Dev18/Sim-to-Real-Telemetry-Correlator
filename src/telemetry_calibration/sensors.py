"""Offline sensor synthesis on a uniform 100 Hz simulation grid."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt


@dataclass(frozen=True)
class Channel:
    sigma: float
    bias: float
    drift_per_s: float
    quantum: float

    def measure(self, t, signal, rng):
        y = signal + self.bias + self.drift_per_s * t
        y = y + rng.normal(0, self.sigma, size=len(t))
        if self.quantum:
            y = np.rint(y / self.quantum) * self.quantum
        return y


# All values are illustrative SI assumptions, not hardware specifications.
CHANNELS = {
    "yaw_rate_radps": Channel(.01, .02, .002, .001),
    "ax_mps2": Channel(.05, .03, .001, .01),
    "ay_mps2": Channel(.05, -.02, .001, .01),
    "ground_speed_mps": Channel(.4, 0, 0, .01),
}


def sample(t, truth, steering, seed, *, channels=None, delay_s=.05):
    """Sample at acquisition time. Only arrival time is exposed for alignment."""
    if channels is None:
        channels = CHANNELS
    if not np.isfinite(delay_s) or delay_s < 0:
        raise ValueError("Delay must be finite and nonnegative")
    if len(t) < 17 or not np.allclose(t, np.arange(len(t)) * .01, rtol=0, atol=1e-10):
        raise ValueError("Expected a 100 Hz grid starting at zero with at least 17 ticks")
    streams = np.random.SeedSequence(seed).spawn(len(CHANNELS))
    arrival = t + delay_s
    imu = pd.DataFrame({"arrival_s": arrival, "sync_delta_rad": steering})
    gps = pd.DataFrame({"arrival_s": arrival[::10]})
    for key, stream in zip(CHANNELS, streams):
        rng = np.random.default_rng(stream)
        signal = np.asarray(truth[key])
        if signal.shape != t.shape or not np.isfinite(signal).all():
            raise ValueError(f"Invalid source channel: {key}")
        if key == "ground_speed_mps":
            # Offline zero-phase anti-aliasing preserves the specified clock offset.
            sos = butter(4, 4, fs=100, output="sos")
            speed = sosfiltfilt(sos, signal)[::10]
            gps[key] = channels[key].measure(t[::10], speed, rng)
        else:
            imu[key] = channels[key].measure(t, signal, rng)
    return imu, gps
