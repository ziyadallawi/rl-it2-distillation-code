"""Classical outer-loop baselines expressed in the same action space (a_cmd)."""
import numpy as np

import config as C
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.enums import DroneModel


class DSLOuterPID:
    """Position PID of DSLPIDControl, rewritten as commanded acceleration.

    DSL gains are in force units (N/m, N/(m/s), N/(m s)); dividing by the
    nominal mass gives the equivalent acceleration gains. Integral clipping
    follows the DSL implementation.
    """

    def __init__(self, dt=1.0 / C.OUTER_FREQ):
        pid = DSLPIDControl(drone_model=DroneModel.CF2X, g=C.G)
        m = pid.GRAVITY / C.G
        self.kp = pid.P_COEFF_FOR / m
        self.ki = pid.I_COEFF_FOR / m
        self.kd = pid.D_COEFF_FOR / m
        self.dt = dt
        self.scale = np.array([C.A_MAX_XY, C.A_MAX_XY, C.A_MAX_Z])
        self.reset()

    def reset(self):
        self.ie = np.zeros(3)

    def __call__(self, obs):
        ep, ev = obs[:3], obs[3:6]   # the PID keeps its own (DSL-clipped) integral
        self.ie = self.ie + ep * self.dt
        self.ie = np.clip(self.ie, -2.0, 2.0)
        self.ie[2] = np.clip(self.ie[2], -0.15, 0.15)
        a = self.kp * ep + self.ki * self.ie + self.kd * ev
        return np.clip(a / self.scale, -1, 1)
