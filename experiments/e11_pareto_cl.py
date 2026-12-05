"""E11: closed-loop test of the Pareto structures of E06d, plus a one-rule (linear) controller.

Question: how many rules does the certified student need in flight?
For each distillation seed s (1-5):
 1. A teacher-labelled dataset in the TRAINING condition: 20 episodes driven by the
    teacher and 20 by the E07 certified IT2 student of seed s.
 2. The x-y student is rebuilt with each antecedent structure on the E06d Pareto front
    (4, 6, 9, 12, 16 IT2 rules, front widths and footprints), and with one rule
    (a single linear gain, the simplest certified controller). Its gains are fitted
    under the extended LMI at rho = 0.999 on the training box (25 alternations).
    The z axis keeps the certified E07 student of seed s, so only x-y changes.
 3. Closed loop on the E07 episodes (seeds 2000-2019, training and wide conditions),
    paired with the E07 9-rule certified student, PID and the teacher.
"""
import os, sys, warnings, time, copy
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments")); warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import config as C
from teacher import TeacherController
from baselines import DSLOuterPID
from student import StudentController, IT2TSK
from distill import rollout, axis_data, A_SCALE
from evaluate import evaluate
from stable_fit import design_matrix, normal_eq, constrained_fit, unconstrained_fit, g_step, mse
from e06b_constrained import VERTS, UMAX
from e06d_structure import build_fis
from e07_seeds import EVAL_SEEDS, make_env
from e08_wide_cert import load_e07, wide_init

RHO = 0.999
FRONT = os.path.join(ROOT, "results", "e06", "e06d_front.csv")


def structures():
    out = {}
    for _, r in pd.read_csv(FRONT).iterrows():
        x = [r.m_p, r.m_v, r.c_p, r.c_v, r.w_p, r.w_v, r.r]
        out[f"IT2 {int(r.rules)} rules"] = x
    return out


def linear_fis():
    """One rule: firing weight 1 everywhere, so u = K y (a certified linear gain)."""
    return IT2TSK(np.array([0.0]), np.array([0.0]), 10.0, 10.0, type1=True)


def fit_xy(fis, Y, U, K_lin, K_pid):
    mask = np.abs(U) < 0.95 * UMAX["xy"]
    H, g, c, n = normal_eq(design_matrix(fis, Y), U, mask)
    R = fis.K.shape[0]
    k0 = wide_init(H, g, c, VERTS["xy"], RHO, K_lin, K_pid, R)
    K, hist = constrained_fit(H, g, c, VERTS["xy"], RHO, np.tile(k0, (R, 1)), iters=25, tol=1e-4)
    with torch.no_grad():
        fis.K[:] = torch.tensor(K)
    return dict(rules=R, mse_free=mse(H, g, c, unconstrained_fit(H, g)), mse_cert=hist[-1],
                ok=g_step(VERTS["xy"], K, RHO)[0])


def run_seed(seed, out_dir, e07_dir):
    torch.set_num_threads(1)
    t0 = time.time()
    teacher = TeacherController(os.path.join(ROOT, "models", "teacher_ppo"))
    base = load_e07("IT2", seed, e07_dir)
    env = make_env("train")
    rng = np.random.default_rng(11000 + seed)
    O, Yl = [], []
    for k, actor in enumerate([teacher, base]):
        for e in range(20):
            o, y = rollout(env, actor, teacher, seed=1100000 + seed * 1000 + k * 100 + e,
                           beta_teacher=1.0 if k == 0 else 0.0, rng=rng)
            O.append(o); Yl.append(y)
    env.close()
    (Y, U), _ = axis_data(np.concatenate(O), np.concatenate(Yl))
    mask = np.abs(U) < 0.95 * UMAX["xy"]
    K_lin, *_ = np.linalg.lstsq(Y[mask], U[mask], rcond=None)
    pid = DSLOuterPID()
    K_pid = np.array([pid.kp[0], pid.kd[0], pid.ki[0]])
    specs = {"Linear 1 rule": linear_fis()}
    specs.update({n: build_fis(x) for n, x in structures().items()})
    specs["IT2 9 rules (E07)"] = copy.deepcopy(base.fis_xy)       # learned antecedents, refitted on this data
    ctls, fits = {}, []
    for name, fis in specs.items():
        info = fit_xy(fis, Y, U, K_lin, K_pid)
        fits.append(dict(seed=seed, controller=name, **info))
        ctls[name] = StudentController(fis, copy.deepcopy(base.fis_z), A_SCALE)
    rows = []
    for cond in ["train", "wide"]:
        env = make_env(cond)
        for name, c in ctls.items():
            df = evaluate(env, c, EVAL_SEEDS, name)
            df["condition"] = cond; df["dseed"] = seed
            rows.append(df)
        env.close()
    pd.concat(rows).to_csv(os.path.join(out_dir, f"e11_eval_seed{seed}.csv"), index=False)
    pd.DataFrame(fits).to_csv(os.path.join(out_dir, f"e11_fits_seed{seed}.csv"), index=False)
    torch.save({n: c.fis_xy.state_dict() for n, c in ctls.items()},
               os.path.join(out_dir, f"e11_xy_students_seed{seed}.pt"))
    return seed, time.time() - t0


def job(s, out_dir="e11", e07_dir="e07"):
    return run_seed(s, out_dir, e07_dir)
