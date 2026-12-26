"""Boundary between recorded inputs and the external vehicle model."""
from dataclasses import dataclass
from functools import partial
import tomllib

import numpy as np
from vehicle_sim.inputs import step_steering
from vehicle_sim.integrators import rk4_step
from vehicle_sim.parameters import VehicleParameters
from vehicle_sim.simulation import simulate

STATE = ("X_m", "Y_m", "psi_rad", "vx_mps", "vy_mps", "r_radps")
CONTROL = ("throttle", "brake", "delta_rad")
NOMINAL = VehicleParameters()
HELD_OUT = frozenset({"double_lane_change", "braking_cornering"})


@dataclass(frozen=True)
class Experiment:
    profile: str
    steering_deg: float
    initial_state: tuple[float, ...]
    duration_s: float
    dt_s: float

    @classmethod
    def load(cls, path):
        with open(path, "rb") as stream:
            config = tomllib.load(stream)
        config["initial_state"] = tuple(config["initial_state"])
        return cls(**config)


def run(case, parameters=NOMINAL, controls=None):
    """Return simulation time, states, commands and separate wall-clock timing."""
    if controls is None:
        if case.profile != "step_steering":
            raise ValueError("This check uses the step_steering calibration profile")
        command = partial(step_steering, steering_deg=case.steering_deg)
    else:
        samples = np.asarray(controls, dtype=float)
        expected = round(case.duration_s / case.dt_s) + 1
        if samples.shape != (expected, 3) or not np.isfinite(samples).all():
            raise ValueError("Expected one finite control triple per tick including the endpoint")

        def command(t):
            # The simulator samples once per tick and holds u[k] across all RK4 stages.
            return samples[round(t / case.dt_s)]

    return simulate(case.initial_state, command, parameters, dt=case.dt_s,
                    duration=case.duration_s, integrator=rk4_step,
                    saturated=True, real_time_execution=False)
