"""E06d: multi-objective search of the antecedent structure (xy student).

Decision vector x = [m_p, m_v, c_p, c_v, w_p, w_v, r]
  m_p, m_v in {2, 3, 4}   number of IT2 sets on e_p and e_v (rules = m_p * m_v)
  c_p, c_v in [0.3, 1.5]  outermost centre (centres symmetric, evenly spaced)
  w_p, w_v in [0.3, 1.5]  upper width as a fraction of the centre spacing
  r in [0.3, 1.0]         lower/upper width ratio (footprint of uncertainty);
                          r >= 0.98 is treated as type-1 (no FOU)
Objectives (minimized): certified fit MSE at rho = RHO (stability-constrained
consequents, E06b method, 8 alternations), and the number of rules.
Data: xy samples of the E06a dataset, unsaturated teacher outputs.
"""
import os, sys, warnings, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments")); warnings.filterwarnings("ignore")

import numpy as np
import torch
import config as C
from student import IT2TSK
from distill import axis_data
from baselines import DSLOuterPID
from stable_fit import design_matrix, normal_eq, constrained_fit, unconstrained_fit, mse
from e06b_constrained import find_init, VERTS

RHO = 0.999
LO = [2, 2, 0.3, 0.3, 0.3, 0.3, 0.3]
HI = [4, 4, 1.5, 1.5, 1.5, 1.5, 1.0]
INT_IDX = (0, 1)
_DATA = {}


def _load(dataset_path):
    if "Y" not in _DATA:
        d = np.load(dataset_path)
        (Y, U), _ = axis_data(d["O"], d["Y"])
        m = np.abs(U) < 0.95 * C.A_MAX_XY
        _DATA["Y"], _DATA["U"] = Y[m], U[m]
        K_lin, *_ = np.linalg.lstsq(_DATA["Y"], _DATA["U"], rcond=None)
        pid = DSLOuterPID()
        _DATA["K_lin"], _DATA["K_pid"] = K_lin, np.array([pid.kp[0], pid.kd[0], pid.ki[0]])
    return _DATA


def build_fis(x):
    mp, mv = int(x[0]), int(x[1])
    cp = np.linspace(-x[2], x[2], mp); cv = np.linspace(-x[3], x[3], mv)
    wp = x[4] * (2 * x[2] / (mp - 1)); wv = x[5] * (2 * x[3] / (mv - 1))
    type1 = x[6] >= 0.98
    f = IT2TSK(cp, cv, wp, wv, type1=type1)
    if not type1:
        with torch.no_grad():
            logit = float(np.log(x[6] / (1 - x[6])))
            f.raw_rp.fill_(logit); f.raw_rv.fill_(logit)
    return f


def fitness(x, dataset_path, iters=8):
    torch.set_num_threads(1)
    D = _load(dataset_path)
    f = build_fis(x)
    Phi = design_matrix(f, D["Y"])
    H, g, c, n = normal_eq(Phi, D["U"])
    R = f.K.shape[0]
    k0 = find_init(H, g, c, VERTS["xy"], RHO, D["K_lin"], D["K_pid"], R)
    if k0 is None:
        return np.array([1e3, R]), np.nan, None
    K, hist = constrained_fit(H, g, c, VERTS["xy"], RHO, np.tile(k0, (R, 1)), iters=iters, tol=1e-4)
    return np.array([hist[-1], R]), mse(H, g, c, unconstrained_fit(H, g)), K


def _worker(args):
    x, path = args
    F, free, K = fitness(x, path)
    return F, free


def batch_evaluator(dataset_path, processes=2):
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    pool = ctx.Pool(processes)
    store = []

    def ev(Xs):
        out = pool.map(_worker, [(x, dataset_path) for x in Xs])
        store.extend([(x, F, free) for x, (F, free) in zip(Xs, out)])
        return np.array([F for F, _ in out])
    return ev, pool, store
