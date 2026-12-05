"""E12: LQR baseline, tuned with a budget at least as large as the distillation data.

Design model (per axis, nominal, inner-loop lag ignored, as is common practice):
    x = [e_p, e_v, z],  de_p/dt = e_v,  de_v/dt = -u,  dz/dt = e_p
discretized at the outer-loop rate. u = K x with K from the discrete LQR
(R = 1, Q = diag(q_p, q_v, q_z)); the same Q is used for all three axes.
The control law has the same output-feedback form as the students
(gains on e_p, e_v and the clipped integral z), so the comparison isolates where
the gains come from: a model-based design versus distillation from the teacher.

Tuning: grid over (q_p, q_v, q_z), each candidate flown on 10 tuning episodes in the
training condition (seeds 3000-3009, disjoint from the evaluation seeds 2000-2019);
the candidate with the lowest mean IAE is kept ("LQR (tuned)"). The certified rate on
the training box is computed for every candidate, and the best candidate certified at
rho = 0.999 on both axes is kept too ("LQR (tuned, certified)").
"""
import os, sys, warnings, itertools, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments")); warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.linalg import solve_discrete_are, expm
import config as C
from evaluate import evaluate
from lmi import best_rate_extended
from stable_fit import g_step
from e06b_constrained import VERTS
from e07_seeds import EVAL_SEEDS, make_env

T = 1.0 / C.OUTER_FREQ
RHO = 0.999
TUNE_SEEDS = list(range(3000, 3010))
GRID = dict(qp=[10, 30, 100, 300, 1000], qv=[1, 10, 30], qz=[1, 10, 100])
A_SCALE = np.array([C.A_MAX_XY, C.A_MAX_XY, C.A_MAX_Z])


def lqr_gain(qp, qv, qz):
    A = np.array([[0, 1, 0], [0, 0, 0], [1, 0, 0]], float)
    B = np.array([[0], [-1], [0]], float)
    M = np.zeros((4, 4)); M[:3, :3] = A; M[:3, 3:] = B
    E = expm(M * T)
    Ad, Bd = E[:3, :3], E[:3, 3:]
    Q = np.diag([qp, qv, qz]); R = np.array([[1.0]])
    P = solve_discrete_are(Ad, Bd, Q, R)
    K = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)   # u = -K x
    return -K.ravel()                                          # gains on [e_p, e_v, z]


class LinearOuter:
    """u = k_p e_p + k_v e_v + k_z z per axis (same feedback form as the students)."""

    def __init__(self, k_xy, k_z):
        self.k = np.array([k_xy, k_xy, k_z])   # rows: x, y, z ; cols: e_p, e_v, z

    def reset(self):
        pass

    def __call__(self, obs):
        ep, ev, z = obs[0:3], obs[3:6], obs[6:9]
        u = self.k[:, 0] * ep + self.k[:, 1] * ev + self.k[:, 2] * z
        return np.clip(u / A_SCALE, -1, 1)


def certified(k_xy, k_z):
    return dict(ok_xy=bool(g_step(VERTS["xy"], np.atleast_2d(k_xy), RHO)[0]),
                ok_z=bool(g_step(VERTS["z"], np.atleast_2d(k_z), RHO)[0]),
                rho_xy=best_rate_extended(VERTS["xy"], [k_xy], iters=10),
                rho_z=best_rate_extended(VERTS["z"], [k_z], iters=10))


def tune_one(q):
    qp, qv, qz = q
    k = lqr_gain(qp, qv, qz)
    env = make_env("train")
    df = evaluate(env, LinearOuter(k, k), TUNE_SEEDS, "LQR")
    env.close()
    return dict(qp=qp, qv=qv, qz=qz, kp=k[0], kv=k[1], kz=k[2], iae=df.iae.mean(),
                final_err=df.final_err.mean(), crash=int(df.crash.sum()), **certified(k, k))


ZGRID = dict(qp=[30, 100, 300, 1000, 3000], qv=[1, 10, 30, 100], qz=[1, 10, 100])


def tune_z(args):
    """Stage 2: z-axis Q tuned separately, x-y gains fixed at the stage-1 best."""
    kxy, q = args
    kz = lqr_gain(*q)
    env = make_env("train")
    df = evaluate(env, LinearOuter(kxy, kz), TUNE_SEEDS, "LQR")
    env.close()
    c = certified(kxy, kz)
    return dict(qp=q[0], qv=q[1], qz=q[2], kp=kz[0], kv=kz[1], kz=kz[2], iae=df.iae.mean(),
                final_err=df.final_err.mean(), crash=int(df.crash.sum()), ok_z=c["ok_z"], rho_z=c["rho_z"])


def zgrid():
    return list(itertools.product(ZGRID["qp"], ZGRID["qv"], ZGRID["qz"]))


def evaluate_gains(kxy, kz, name):
    rows = []
    for cond in ["train", "wide"]:
        env = make_env(cond)
        df = evaluate(env, LinearOuter(kxy, kz), EVAL_SEEDS, name)
        df["condition"] = cond; df["dseed"] = -1
        rows.append(df)
        env.close()
    return pd.concat(rows)


def front_one(args):
    """Effort-matched check: one x-y LQR candidate (z fixed at the stage-2 best) on the evaluation episodes."""
    kxy, kz, cond, tag = args
    env = make_env(cond)
    df = evaluate(env, LinearOuter(kxy, kz), EVAL_SEEDS, tag)
    env.close()
    df["condition"] = cond; df["dseed"] = -1
    return df


def grid():
    return list(itertools.product(GRID["qp"], GRID["qv"], GRID["qz"]))


def evaluate_final(row, name, out_dir):
    k = np.array([row["kp"], row["kv"], row["kz"]])
    rows = []
    for cond in ["train", "wide"]:
        env = make_env(cond)
        df = evaluate(env, LinearOuter(k, k), EVAL_SEEDS, name)
        df["condition"] = cond; df["dseed"] = -1
        rows.append(df)
        env.close()
    return pd.concat(rows)
