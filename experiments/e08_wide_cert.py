"""E08: certified distillation on the wide uncertainty box.

E07 showed that the students certified on the training box (g in [0.72, 1.34],
xy beta in [0.09, 0.13]) lose about 8.5 % IAE to PID outside the training ranges,
and that none of them is certified on the wide box that covers the wide condition.
Here the rule gains are refitted under the extended LMI on that wide box instead,
with the same decay rate rho = 0.999 and the same antecedents.

For each distillation seed s (1-5) and student type (IT2, T1):
 1. Antecedents are taken from the E07 certified student of seed s (only K changes).
 2. A teacher-labelled dataset is collected in the WIDE condition: 20 episodes
    driven by the teacher, 20 by the E07 certified IT2 student and 20 by the E07
    certified T1 student (seed s).
 3. The gains are refitted at rho = 0.999 on the wide box (and checked on it).
 4. Closed loop on the same 20 episodes per condition as E07 (seeds 2000-2019),
    so every result is paired with the E07 students, the teacher and PID.
"""
import os, sys, warnings, copy, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments")); warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import config as C
from teacher import TeacherController
from baselines import DSLOuterPID
from student import StudentController
from distill import rollout, axis_data, new_fis, A_SCALE
from evaluate import evaluate
from lmi import best_rate_extended
from stable_fit import design_matrix, normal_eq, constrained_fit, unconstrained_fit, g_step, mse
from e06b_constrained import VERTS, UMAX
from e07_seeds import WIDE_VERTS, EVAL_SEEDS, make_env

RHO = 0.999
# soft single gains used as extra starting candidates (E08 feasibility cell: certified on the wide box)
SOFT = [np.array(k, float) for k in
        [(3, 3, 1), (3, 4, 1), (2, 3, 0.6), (4, 4, 1), (4, 5, 1), (2, 2, 0.3), (3, 3, 0.6)]]


def load_e07(stype, seed, e07_dir):
    d = torch.load(os.path.join(e07_dir, f"e07_{stype.lower()}_cert_seed{seed}.pt"))
    t1 = stype == "T1"
    fxy, fz = new_fis(t1), new_fis(t1)
    fxy.load_state_dict(d["xy"]); fz.load_state_dict(d["z"])
    return StudentController(fxy, fz, A_SCALE)


def wide_init(H, g, c, verts, rho, K_lin, K_pid, R):
    cands = list(SOFT)
    for a in np.linspace(0, 1, 6):
        base = a * K_lin + (1 - a) * K_pid
        for s in [1.0, 0.7, 0.5, 0.35, 0.25]:          # also scaled-down blends
            for ki_scale in [1.0, 1.5, 2.0]:
                k = s * base.copy(); k[2] = max(k[2], 1e-3) * ki_scale
                cands.append(k)
    for k in sorted(cands, key=lambda k: mse(H, g, c, np.tile(k, (R, 1)))):
        if g_step(verts, np.atleast_2d(k), rho)[0]:
            return k
    return None


def certify_wide(st, data, K_pid):
    out, info = {}, {}
    fis = {"xy": copy.deepcopy(st.fis_xy), "z": copy.deepcopy(st.fis_z)}
    for ax in ["xy", "z"]:
        Y, U = data[ax]
        mask = np.abs(U) < 0.95 * UMAX[ax]
        H, g, c, n = normal_eq(design_matrix(fis[ax], Y), U, mask)
        R = fis[ax].K.shape[0]
        K_old = fis[ax].K.detach().numpy().copy()
        K_lin, *_ = np.linalg.lstsq(Y[mask], U[mask], rcond=None)
        k0 = wide_init(H, g, c, WIDE_VERTS[ax], RHO, K_lin, K_pid[ax], R)
        if k0 is None:
            raise RuntimeError(f"no certified start on the wide box ({ax})")
        K, hist = constrained_fit(H, g, c, WIDE_VERTS[ax], RHO, np.tile(k0, (R, 1)), iters=25, tol=1e-4)
        info[ax] = dict(n=n, mse_free=mse(H, g, c, unconstrained_fit(H, g)),
                        mse_e07cert=mse(H, g, c, K_old), mse_widecert=hist[-1],
                        ok_wide=g_step(WIDE_VERTS[ax], K, RHO)[0],
                        ok_train=g_step(VERTS[ax], K, RHO)[0],
                        rho_wide=best_rate_extended(WIDE_VERTS[ax], list(K), iters=10),
                        rho_train=best_rate_extended(VERTS[ax], list(K), iters=10))
        with torch.no_grad():
            fis[ax].K[:] = torch.tensor(K)
    return StudentController(fis["xy"], fis["z"], A_SCALE), info


def run_seed(seed, out_dir, e07_dir):
    torch.set_num_threads(1)
    t0 = time.time()
    teacher = TeacherController(os.path.join(ROOT, "models", "teacher_ppo"))
    e07 = {s: load_e07(s, seed, e07_dir) for s in ["IT2", "T1"]}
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
    data = {"xy": (Yxy, Uxy), "z": (Yz, Uz)}
    pid = DSLOuterPID()
    K_pid = {"xy": np.array([pid.kp[0], pid.kd[0], pid.ki[0]]), "z": np.array([pid.kp[2], pid.kd[2], pid.ki[2]])}
    ctls, fits = {}, []
    for stype in ["IT2", "T1"]:
        ctls[f"{stype} wide-cert"], info = certify_wide(e07[stype], data, K_pid)
        for ax, d in info.items():
            fits.append(dict(seed=seed, student=stype, axis=ax, **d))
    rows = []
    for cond in ["train", "wide"]:
        env = make_env(cond)
        for name, c in ctls.items():
            df = evaluate(env, c, EVAL_SEEDS, name)
            df["condition"] = cond; df["dseed"] = seed
            rows.append(df)
        env.close()
    pd.concat(rows).to_csv(os.path.join(out_dir, f"e08_eval_seed{seed}.csv"), index=False)
    pd.DataFrame(fits).to_csv(os.path.join(out_dir, f"e08_fits_seed{seed}.csv"), index=False)
    for stype in ["IT2", "T1"]:
        st = ctls[f"{stype} wide-cert"]
        torch.save({"xy": st.fis_xy.state_dict(), "z": st.fis_z.state_dict()},
                   os.path.join(out_dir, f"e08_{stype.lower()}_widecert_seed{seed}.pt"))
    return seed, time.time() - t0


def job(s, out_dir="e08", e07_dir="e07"):
    return run_seed(s, out_dir, e07_dir)
