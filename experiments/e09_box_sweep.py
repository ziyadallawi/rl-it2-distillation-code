"""E09: trade-off between the size of the certified uncertainty box and performance.

The certification box is interpolated between the training box (lam = 0) and the
wide box of E07/E08 (lam = 1):
    beta_xy : (0.09, 0.13) -> (0.08, 0.15)
    beta_z  : (0.90, 1.00) -> (0.85, 1.00)
    g       : (0.72, 1.34) -> (0.55, 1.90)
For each distillation seed (1-5), the IT2 student of E07 keeps its antecedents and
its rule gains are refitted at rho = 0.999 on each box, all on ONE dataset: the
wide-condition dataset of E08 (same seeds, so lam = 1 reproduces E08). The closed
loop is run for lam in {0, 0.25, 0.5, 0.75} on the E07 episodes; lam = 1 is taken
from E08. Only IT2 is used, since E07/E08 found IT2 and T1 equivalent.
"""
import os, sys, warnings, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments")); warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import copy
import config as C
from teacher import TeacherController
from baselines import DSLOuterPID
from student import StudentController
from distill import rollout, axis_data, A_SCALE
from evaluate import evaluate
from lmi import vertices, best_rate_extended
from stable_fit import design_matrix, normal_eq, constrained_fit, unconstrained_fit, g_step, mse
from e06b_constrained import UMAX
from e07_seeds import EVAL_SEEDS, make_env
from e08_wide_cert import load_e07, wide_init, RHO

T = 1.0 / C.OUTER_FREQ
LAMS = [0.0, 0.25, 0.5, 0.75, 1.0]
EVAL_LAMS = [0.0, 0.25, 0.5, 0.75]
BOX0 = dict(bxy=(0.09, 0.13), bz=(0.90, 1.00), g=(0.72, 1.34))
BOX1 = dict(bxy=(0.08, 0.15), bz=(0.85, 1.00), g=(0.55, 1.90))


def box(lam):
    mix = lambda a, b: tuple((1 - lam) * np.array(a) + lam * np.array(b))
    b = {k: mix(BOX0[k], BOX1[k]) for k in BOX0}
    return b, {"xy": vertices(T, b["bxy"], b["g"]), "z": vertices(T, b["bz"], b["g"])}


def collect_e08_data(seed, teacher, e07):
    """Same episodes and seeds as e08_wide_cert.run_seed."""
    env = make_env("wide")
    rng = np.random.default_rng(5000 + seed)
    O, Y = [], []
    for k, actor in enumerate([teacher, e07["IT2"], e07["T1"]]):
        for e in range(20):
            o, y = rollout(env, actor, teacher, seed=800000 + seed * 1000 + k * 100 + e,
                           beta_teacher=1.0 if k == 0 else 0.0, rng=rng)
            O.append(o); Y.append(y)
    env.close()
    (Yxy, Uxy), (Yz, Uz) = axis_data(np.concatenate(O), np.concatenate(Y))
    return {"xy": (Yxy, Uxy), "z": (Yz, Uz)}


def refit(st, data, verts, K_pid):
    fis = {"xy": copy.deepcopy(st.fis_xy), "z": copy.deepcopy(st.fis_z)}
    info = {}
    for ax in ["xy", "z"]:
        Y, U = data[ax]
        mask = np.abs(U) < 0.95 * UMAX[ax]
        H, g, c, n = normal_eq(design_matrix(fis[ax], Y), U, mask)
        R = fis[ax].K.shape[0]
        K_lin, *_ = np.linalg.lstsq(Y[mask], U[mask], rcond=None)
        k0 = wide_init(H, g, c, verts[ax], RHO, K_lin, K_pid[ax], R)
        K, hist = constrained_fit(H, g, c, verts[ax], RHO, np.tile(k0, (R, 1)), iters=25, tol=1e-4)
        info[ax] = dict(mse_free=mse(H, g, c, unconstrained_fit(H, g)), mse_cert=hist[-1],
                        ok=g_step(verts[ax], K, RHO)[0], k_mean=K.mean(0).round(3).tolist())
        with torch.no_grad():
            fis[ax].K[:] = torch.tensor(K)
    return StudentController(fis["xy"], fis["z"], A_SCALE), info


def run_seed(seed, out_dir, e07_dir):
    torch.set_num_threads(1)
    t0 = time.time()
    teacher = TeacherController(os.path.join(ROOT, "models", "teacher_ppo"))
    e07 = {s: load_e07(s, seed, e07_dir) for s in ["IT2", "T1"]}
    data = collect_e08_data(seed, teacher, e07)
    pid = DSLOuterPID()
    K_pid = {"xy": np.array([pid.kp[0], pid.kd[0], pid.ki[0]]), "z": np.array([pid.kp[2], pid.kd[2], pid.ki[2]])}
    fits, ctls = [], {}
    for lam in LAMS:
        b, verts = box(lam)
        ctl, info = refit(e07["IT2"], data, verts, K_pid)
        for ax, d in info.items():
            fits.append(dict(seed=seed, lam=lam, axis=ax, g_lo=b["g"][0], g_hi=b["g"][1], **d))
        if lam in EVAL_LAMS:
            ctls[f"IT2 box{lam:.2f}"] = ctl
    rows = []
    for cond in ["train", "wide"]:
        env = make_env(cond)
        for name, c in ctls.items():
            df = evaluate(env, c, EVAL_SEEDS, name)
            df["condition"] = cond; df["dseed"] = seed
            rows.append(df)
        env.close()
    pd.concat(rows).to_csv(os.path.join(out_dir, f"e09_eval_seed{seed}.csv"), index=False)
    pd.DataFrame(fits).to_csv(os.path.join(out_dir, f"e09_fits_seed{seed}.csv"), index=False)
    return seed, time.time() - t0


def job(s, out_dir="e09", e07_dir="e07"):
    return run_seed(s, out_dir, e07_dir)
