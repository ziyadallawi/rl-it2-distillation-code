"""E07: repeat the distillation with several seeds and test outside the training ranges.

For each distillation seed s (the PPO teacher is the same for all seeds):
 1. DAgger, IT2 and T1 students (4 iterations x 20 episodes, seed s).
 2. A shared teacher-labelled dataset: 20 episodes driven by the teacher,
    20 by the IT2 student and 20 by the T1 student (seed s).
 3. Certified refit of both students' rule gains at rho = 0.999 (E06b method).
 4. Closed loop, 20 episodes each (seeds 2000-2019), in two conditions:
      train : the training randomization ranges (config.DR), noise x1
      wide  : config.DR_WIDE (mass/inertia +/-35 %, thrust +/-20 %, wind 0.8 m/s^2), noise x2
    for the four students (IT2/T1, free/certified).
 5. LMI check of each certified student on a wider uncertainty box
    (g in [0.55, 1.90], xy beta in [0.08, 0.15]) that covers the wide condition.
Teacher and PID are evaluated once on the same episodes (run_reference).
"""
import os, sys, warnings, copy, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments")); warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import config as C
from env_outer import OuterLoopQuadEnv
from teacher import TeacherController
from baselines import DSLOuterPID
from student import StudentController
from distill import dagger, rollout, axis_data, A_SCALE
from evaluate import evaluate
from lmi import vertices, best_rate_extended
from stable_fit import design_matrix, normal_eq, constrained_fit, unconstrained_fit, g_step, mse
from e06b_constrained import find_init, VERTS, UMAX

RHO = 0.999
EVAL_SEEDS = list(range(2000, 2020))
T = 1.0 / C.OUTER_FREQ
WIDE_VERTS = {"xy": vertices(T, (0.08, 0.15), (0.55, 1.90)), "z": vertices(T, (0.85, 1.00), (0.55, 1.90))}


def make_env(cond):
    if cond == "train":
        return OuterLoopQuadEnv(randomize=True, noise=True)
    return OuterLoopQuadEnv(randomize=True, noise=True, dr=C.DR_WIDE, noise_scale=C.NOISE_SCALE_WIDE)


def certify(st, data, K_pid):
    """Refit both axis groups of student `st` under the LMI; returns a new controller and info."""
    out, info = {}, {}
    fis = {"xy": copy.deepcopy(st.fis_xy), "z": copy.deepcopy(st.fis_z)}
    for ax in ["xy", "z"]:
        Y, U = data[ax]
        mask = np.abs(U) < 0.95 * UMAX[ax]
        H, g, c, n = normal_eq(design_matrix(fis[ax], Y), U, mask)
        R = fis[ax].K.shape[0]
        K_lin, *_ = np.linalg.lstsq(Y[mask], U[mask], rcond=None)
        k0 = find_init(H, g, c, VERTS[ax], RHO, K_lin, K_pid[ax], R)
        K, hist = constrained_fit(H, g, c, VERTS[ax], RHO, np.tile(k0, (R, 1)), iters=25, tol=1e-4)
        info[ax] = dict(mse_free=mse(H, g, c, unconstrained_fit(H, g)), mse_cert=hist[-1],
                        ok=g_step(VERTS[ax], K, RHO)[0],
                        rho_wide=best_rate_extended(WIDE_VERTS[ax], list(K), iters=10))
        with torch.no_grad():
            fis[ax].K[:] = torch.tensor(K)
    return StudentController(fis["xy"], fis["z"], A_SCALE), info


def run_seed(seed, out_dir):
    torch.set_num_threads(1)
    t0 = time.time()
    teacher = TeacherController(os.path.join(ROOT, "models", "teacher_ppo"))
    env = OuterLoopQuadEnv(randomize=True, noise=True)
    free = {}
    for stype, t1 in [("IT2", False), ("T1", True)]:
        free[stype], _ = dagger(env, teacher, type1=t1, iters=4, eps_per_iter=20, seed=seed,
                                log=lambda *a: None)
    # shared dataset for the certified refit
    rng = np.random.default_rng(1000 + seed)
    O, Y = [], []
    for k, actor in enumerate([teacher, free["IT2"], free["T1"]]):
        for e in range(20):
            o, y = rollout(env, actor, teacher, seed=700000 + seed * 1000 + k * 100 + e,
                           beta_teacher=1.0 if k == 0 else 0.0, rng=rng)
            O.append(o); Y.append(y)
    env.close()
    (Yxy, Uxy), (Yz, Uz) = axis_data(np.concatenate(O), np.concatenate(Y))
    data = {"xy": (Yxy, Uxy), "z": (Yz, Uz)}
    pid = DSLOuterPID()
    K_pid = {"xy": np.array([pid.kp[0], pid.kd[0], pid.ki[0]]), "z": np.array([pid.kp[2], pid.kd[2], pid.ki[2]])}
    ctls, fits = {}, []
    for stype in ["IT2", "T1"]:
        ctls[f"{stype} free"] = free[stype]
        ctls[f"{stype} certified"], info = certify(free[stype], data, K_pid)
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
    ev = pd.concat(rows)
    ev.to_csv(os.path.join(out_dir, f"e07_eval_seed{seed}.csv"), index=False)
    pd.DataFrame(fits).to_csv(os.path.join(out_dir, f"e07_fits_seed{seed}.csv"), index=False)
    for stype in ["IT2", "T1"]:
        st = ctls[f"{stype} certified"]
        torch.save({"xy": st.fis_xy.state_dict(), "z": st.fis_z.state_dict()},
                   os.path.join(out_dir, f"e07_{stype.lower()}_cert_seed{seed}.pt"))
    return seed, time.time() - t0


def job(s, out_dir="e07"):
    """Pool worker: s = 0 runs the teacher/PID reference, s >= 1 one distillation seed."""
    if s == 0:
        run_reference(out_dir)
        return ("reference", 0.0)
    return run_seed(s, out_dir)


def run_reference(out_dir):
    torch.set_num_threads(1)
    ctls = {"Teacher (PPO)": TeacherController(os.path.join(ROOT, "models", "teacher_ppo")),
            "PID": DSLOuterPID()}
    rows = []
    for cond in ["train", "wide"]:
        env = make_env(cond)
        for name, c in ctls.items():
            df = evaluate(env, c, EVAL_SEEDS, name)
            df["condition"] = cond; df["dseed"] = -1
            rows.append(df)
        env.close()
    ev = pd.concat(rows)
    ev.to_csv(os.path.join(out_dir, "e07_eval_reference.csv"), index=False)
    return ev
