"""All parameters of the RL-to-IT2 distillation study in one place.

Every experiment imports from here, so a reviewer-requested change is made once.
"""
import numpy as np

# ---------------------------------------------------------------- simulation
PYB_FREQ = 240          # physics and inner attitude loop rate [Hz]
OUTER_FREQ = 48         # outer (position) loop rate [Hz]
INNER_PER_OUTER = PYB_FREQ // OUTER_FREQ
EPISODE_SEC = 6.0       # episode length for regulation [s]
G = 9.8

# ---------------------------------------------------------------- outer-loop action
# The outer controller outputs a commanded acceleration a_cmd (m/s^2) per axis.
# It is mapped to collective thrust and roll/pitch set-points through the same
# thrust-vector geometry used by the DSL PID controller, using NOMINAL mass.
A_MAX_XY = 4.0
A_MAX_Z = 4.0
MAX_TILT_DEG = 35.0     # set-point tilt limit applied after the thrust-vector map
Z_MAX = 1.0             # clip of the integral state z = int(e_p) dt [m s]

# ---------------------------------------------------------------- task (regulation)
TARGET = np.array([0.0, 0.0, 1.0])
INIT_POS_RANGE = np.array([1.0, 1.0, 0.5])   # uniform +/- around TARGET
INIT_VEL_RANGE = np.array([0.5, 0.5, 0.3])
CRASH_POS_ERR = 2.5      # [m] episode terminates if |e_p| exceeds this
CRASH_TILT_DEG = 70.0
MIN_Z = 0.05

# ---------------------------------------------------------------- domain randomization
DR = dict(
    mass=0.20,        # +/- relative
    inertia=0.20,
    kf=0.10,
    wind_acc=0.4,     # constant wind as acceleration bound [m/s^2] per horizontal axis
    wind_acc_z=0.2,
)
NOISE = dict(pos=0.005, vel=0.02)   # std of measurement noise [m], [m/s]
# E07 out-of-distribution test: wider than training, noise doubled
DR_WIDE = dict(mass=0.35, inertia=0.35, kf=0.20, wind_acc=0.8, wind_acc_z=0.4)
NOISE_SCALE_WIDE = 2.0

# ---------------------------------------------------------------- reward
# Every term except the penalties is positive, so surviving is always better than crashing.
# r = alive + exp(-|e_p|^2/s_p) + c_v exp(-|e_v|^2/s_v) - w_a |a|^2 - w_da |da|^2 ; crash adds `crash`
REWARD = dict(alive=1.0, s_p=0.2, c_v=0.3, s_v=0.5, w_a=0.01, w_da=0.02, crash=-10.0)

# ---------------------------------------------------------------- seeds
TRAIN_SEED = 0
EVAL_SEEDS = list(range(1000, 1030))   # 30 evaluation episodes
