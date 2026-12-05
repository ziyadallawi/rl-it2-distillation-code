"""E06b: refit the TSK consequents under the extended-LMI stability constraint.

Antecedents (centres, widths, FOU) are kept from the E03 students; only the rule
gains K_j are refitted on the E06a dataset, on samples where the teacher is not
saturated (|u| < 0.95 u_max; the LMI model is valid in the unsaturated region).
For each student type (IT2, T1) and axis group (xy shared, z):
  free   : unconstrained least squares (no certificate)
  rho=r  : alternating constrained fit, certified decay rate r per outer step
The starting point is the best-fitting certified single gain among a small set of
candidates (the global LS gain, the DSL PID gain and blends of the two, with the
integral gain raised if needed).
"""
import os, sys, warnings, itertools, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments")); warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import config as C
from lmi import vertices
from distill import axis_data
from baselines import DSLOuterPID
from e04_evaluate import load_student, BETA_XY, BETA_Z, G_RNG
from stable_fit import (design_matrix, normal_eq, constrained_fit, unconstrained_fit,
                        g_step, mse)

T = 1.0 / C.OUTER_FREQ
VERTS = {"xy": vertices(T, BETA_XY, G_RNG), "z": vertices(T, BETA_Z, G_RNG)}
UMAX = {"xy": C.A_MAX_XY, "z": C.A_MAX_Z}


def find_init(H, g, c, verts, rho, K_lin, K_pid, R):
    cands = []
    for a in np.linspace(0, 1, 6):
        base = a * K_lin + (1 - a) * K_pid
        for ki_scale in [1.0, 1.5, 2.0, 3.0]:
            k = base.copy(); k[2] = max(k[2], 1e-3) * ki_scale
            cands.append(k)
    best = None
    for k in sorted(cands, key=lambda k: mse(H, g, c, np.tile(k, (R, 1)))):
        if g_step(verts, np.atleast_2d(k), rho)[0]:
            best = k
            break
    return best


def run(dataset_path, out_dir, rhos=(0.9995, 0.999, 0.998), iters=25, log=print):
    d = np.load(dataset_path)
    (Yxy, Uxy), (Yz, Uz) = axis_data(d["O"], d["Y"])
    data = {"xy": (Yxy, Uxy), "z": (Yz, Uz)}
    pid = DSLOuterPID()
    K_pid = {"xy": np.array([pid.kp[0], pid.kd[0], pid.ki[0]]),
             "z": np.array([pid.kp[2], pid.kd[2], pid.ki[2]])}
    rows, gains = [], []
    for stype in ["it2", "t1"]:
        st = load_student(stype)
        fis = {"xy": st.fis_xy, "z": st.fis_z}
        for ax in ["xy", "z"]:
            Y, U = data[ax]
            mask = np.abs(U) < 0.95 * UMAX[ax]
            Phi = design_matrix(fis[ax], Y)
            H, g, c, n = normal_eq(Phi, U, mask)
            R = fis[ax].K.shape[0]
            K_e03 = fis[ax].K.detach().numpy().copy()
            K_free = unconstrained_fit(H, g)
            K_lin, *_ = np.linalg.lstsq(Y[mask], U[mask], rcond=None)
            for name, K in [("E03 (gradient)", K_e03), ("free LS", K_free)]:
                rows.append(dict(student=stype, axis=ax, fit=name, rho=np.nan, mse=mse(H, g, c, K),
                                 certified_0p9999=g_step(VERTS[ax], K, 0.9999)[0], n=n, iters=0, sec=0.0))
                gains.append(dict(student=stype, axis=ax, fit=name, K=K))
            for rho in rhos:
                t0 = time.time()
                k0 = find_init(H, g, c, VERTS[ax], rho, K_lin, K_pid[ax], R)
                if k0 is None:
                    log(f"{stype} {ax} rho={rho}: no certified start found")
                    rows.append(dict(student=stype, axis=ax, fit=f"certified", rho=rho, mse=np.nan,
                                     certified_0p9999=False, n=n, iters=0, sec=time.time() - t0))
                    continue
                K, hist = constrained_fit(H, g, c, VERTS[ax], rho, np.tile(k0, (R, 1)), iters=iters, tol=1e-4)
                ok = g_step(VERTS[ax], K, rho)[0]
                rows.append(dict(student=stype, axis=ax, fit="certified", rho=rho, mse=hist[-1],
                                 certified_0p9999=ok, n=n, iters=len(hist) - 1, sec=time.time() - t0,
                                 mse_start=hist[0]))
                gains.append(dict(student=stype, axis=ax, fit=f"certified rho={rho}", K=K))
                log(f"{stype} {ax} rho={rho}: mse {hist[0]:.4f} -> {hist[-1]:.4f} ({len(hist)-1} it, "
                    f"{time.time()-t0:.0f}s), recheck {ok}")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "e06b_fits.csv"), index=False)
    np.save(os.path.join(out_dir, "e06b_gains.npy"), np.array(gains, dtype=object), allow_pickle=True)
    return df, gains
