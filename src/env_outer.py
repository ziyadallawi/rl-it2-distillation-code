"""Outer-loop quadrotor environment built on gym-pybullet-drones (CF2X).

The learning agent (or any outer controller) sees only the tracking errors
    obs = [e_p (3), e_v (3), z (3)],  e_p = p_ref - p,  e_v = v_ref - v,
    z = clip(integral of measured e_p, +/- Z_MAX)  (integral state, removes the
    steady-state error caused by wind and mass/thrust mismatch)
and outputs a commanded acceleration a_cmd in R^3 (normalized to [-1, 1]).
a_cmd is turned into collective thrust and roll/pitch set-points with the
thrust-vector geometry of DSLPIDControl (nominal mass), and the fixed DSL
attitude PID runs at PYB_FREQ inside each outer step. The inner loop is the
same for every compared method.
"""
import math
import sys
import os

import numpy as np
import gymnasium as gym
import pybullet as p
from scipy.spatial.transform import Rotation

from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.enums import DroneModel, Physics

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C


class InnerAttitudeLoop:
    """Thrust-vector map + DSL attitude PID (nominal parameters, never retuned)."""

    def __init__(self):
        self.pid = DSLPIDControl(drone_model=DroneModel.CF2X, g=C.G)
        self.m_nom = self.pid.GRAVITY / C.G
        self.max_tilt = math.radians(C.MAX_TILT_DEG)

    def reset(self):
        self.pid.reset()

    def setpoints(self, a_cmd, cur_quat, yaw_ref=0.0):
        """Commanded acceleration -> (thrust in PWM units, target euler)."""
        f = self.m_nom * (np.asarray(a_cmd, float) + np.array([0.0, 0.0, C.G]))
        f[2] = max(f[2], 0.1 * self.m_nom * C.G)
        # tilt limit on the desired thrust direction
        horiz = np.linalg.norm(f[:2])
        max_h = f[2] * math.tan(self.max_tilt)
        if horiz > max_h:
            f[:2] *= max_h / horiz
        rot = np.array(p.getMatrixFromQuaternion(cur_quat)).reshape(3, 3)
        scalar = max(0.0, float(np.dot(f, rot[:, 2])))
        thrust = (math.sqrt(scalar / (4 * self.pid.KF)) - self.pid.PWM2RPM_CONST) / self.pid.PWM2RPM_SCALE
        z_ax = f / np.linalg.norm(f)
        x_c = np.array([math.cos(yaw_ref), math.sin(yaw_ref), 0.0])
        y_ax = np.cross(z_ax, x_c); y_ax /= np.linalg.norm(y_ax)
        x_ax = np.cross(y_ax, z_ax)
        target_euler = Rotation.from_matrix(np.vstack([x_ax, y_ax, z_ax]).T).as_euler('XYZ')
        return thrust, target_euler

    def rpm(self, dt, thrust, cur_quat, target_euler):
        return self.pid._dslPIDAttitudeControl(dt, thrust, cur_quat, target_euler, np.zeros(3))


class OuterLoopQuadEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, randomize=True, noise=True, reference=None, episode_sec=C.EPISODE_SEC,
                 dr=None, noise_scale=1.0):
        super().__init__()
        self.randomize = randomize
        self.noise = noise
        self.dr = dict(C.DR) if dr is None else dict(dr)      # randomization ranges (default: training)
        self.noise_scale = noise_scale
        self.reference = reference          # callable t -> (p_ref, v_ref, a_ref) or None (regulation)
        self.n_outer = int(round(episode_sec * C.OUTER_FREQ))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(9,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        self.a_scale = np.array([C.A_MAX_XY, C.A_MAX_XY, C.A_MAX_Z])
        self.sim = CtrlAviary(drone_model=DroneModel.CF2X, num_drones=1,
                              physics=Physics.PYB_DRAG, pyb_freq=C.PYB_FREQ,
                              ctrl_freq=C.PYB_FREQ, gui=False, user_debug_gui=False)
        self.kf_nom = self.sim.KF
        self.inner = InnerAttitudeLoop()
        self.dt_in = 1.0 / C.PYB_FREQ

    # ------------------------------------------------------------ helpers
    def _ref(self, t):
        if self.reference is None:
            return C.TARGET.copy(), np.zeros(3), np.zeros(3)
        return self.reference(t)

    def _state(self):
        s = self.sim._getDroneStateVector(0)
        return s[0:3], s[3:7], s[7:10], s[10:13]   # pos, quat, rpy, vel

    def _obs(self, integrate=True):
        pos, _, _, vel = self._state()
        p_ref, v_ref, _ = self._ref(self.t)
        if self.noise:
            pos = pos + self.np_random.normal(0, C.NOISE["pos"] * self.noise_scale, 3)
            vel = vel + self.np_random.normal(0, C.NOISE["vel"] * self.noise_scale, 3)
        ep = p_ref - pos
        if integrate:
            self.z = np.clip(self.z + ep / C.OUTER_FREQ, -C.Z_MAX, C.Z_MAX)
        return np.concatenate([ep, v_ref - vel, self.z]).astype(np.float32)

    def _apply_params(self):
        body = self.sim.DRONE_IDS[0]
        r = self.np_random
        if self.randomize:
            D = self.dr
            fm = 1 + r.uniform(-D["mass"], D["mass"])
            fj = 1 + r.uniform(-D["inertia"], D["inertia"])
            fk = 1 + r.uniform(-D["kf"], D["kf"])
            w = np.array([r.uniform(-D["wind_acc"], D["wind_acc"]),
                          r.uniform(-D["wind_acc"], D["wind_acc"]),
                          r.uniform(-D["wind_acc_z"], D["wind_acc_z"])])
        else:
            fm = fj = fk = 1.0
            w = np.zeros(3)
        if self.override is not None:
            fm = self.override.get("mass", fm); fj = self.override.get("inertia", fj)
            fk = self.override.get("kf", fk); w = np.asarray(self.override.get("wind", w), float)
        m = self.sim.M * fm
        J = np.diag(self.sim.J) * fj
        p.changeDynamics(body, -1, mass=m, localInertiaDiagonal=J.tolist(), physicsClientId=self.sim.CLIENT)
        self.sim.KF = self.kf_nom * fk
        self.wind_force = m * w
        self.params = dict(mass=fm, inertia=fj, kf=fk, wind=w)

    # ------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.override = (options or {}).get("params")
        r = self.np_random
        p0, v0, _ = self._ref(0.0)
        init = (options or {}).get("init")
        if init is None:
            pos0 = p0 + r.uniform(-C.INIT_POS_RANGE, C.INIT_POS_RANGE)
            vel0 = v0 + r.uniform(-C.INIT_VEL_RANGE, C.INIT_VEL_RANGE)
        else:
            pos0, vel0 = np.asarray(init[0], float), np.asarray(init[1], float)
        self.sim.INIT_XYZS = pos0.reshape(1, 3)
        self.sim.reset(seed=int(r.integers(1 << 30)))
        p.resetBaseVelocity(self.sim.DRONE_IDS[0], linearVelocity=vel0.tolist(),
                            physicsClientId=self.sim.CLIENT)
        self.sim._updateAndStoreKinematicInformation()
        self._apply_params()
        self.inner.reset()
        self.t = 0.0
        self.k = 0
        self.last_a = np.zeros(3)
        self.z = np.zeros(3)
        return self._obs(integrate=False), {}

    def step(self, action):
        a_norm = np.clip(np.asarray(action, float), -1, 1)
        a_cmd = a_norm * self.a_scale
        _, _, a_ref = self._ref(self.t)
        a_total = a_cmd + a_ref                  # reference feed-forward (zero in regulation)
        body = self.sim.DRONE_IDS[0]
        for _ in range(C.INNER_PER_OUTER):
            pos_w, quat, _, _ = self._state()
            thrust, eul = self.inner.setpoints(a_total, quat)
            rpm = self.inner.rpm(self.dt_in, thrust, quat, eul)
            # wind acts at the centre of mass (WORLD_FRAME needs the world position)
            p.applyExternalForce(body, -1, forceObj=self.wind_force.tolist(), posObj=pos_w.tolist(),
                                 flags=p.WORLD_FRAME, physicsClientId=self.sim.CLIENT)
            self.sim.step(rpm.reshape(1, 4))
        self.t += 1.0 / C.OUTER_FREQ
        self.k += 1
        obs = self._obs()
        pos, _, rpy, vel = self._state()
        p_ref, v_ref, _ = self._ref(self.t)
        ep, ev = p_ref - pos, v_ref - vel
        R = C.REWARD
        crash = (np.linalg.norm(ep) > C.CRASH_POS_ERR or pos[2] < C.MIN_Z
                 or max(abs(rpy[0]), abs(rpy[1])) > math.radians(C.CRASH_TILT_DEG))
        da = a_norm - self.last_a
        reward = (R["alive"] + np.exp(-(ep @ ep) / R["s_p"]) + R["c_v"] * np.exp(-(ev @ ev) / R["s_v"])
                  - R["w_a"] * (a_norm @ a_norm) - R["w_da"] * (da @ da))
        if crash:
            reward += R["crash"]
        self.last_a = a_norm
        truncated = self.k >= self.n_outer
        info = dict(pos=pos, vel=vel, rpy=rpy, p_ref=p_ref, a_cmd=a_cmd, crash=crash)
        return obs, float(reward), bool(crash), bool(truncated), info

    def close(self):
        self.sim.close()
