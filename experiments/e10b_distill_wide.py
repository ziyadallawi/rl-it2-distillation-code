"""E10b: distil and certify students of the wide-range teacher (E10a).

For each distillation seed s (1-5), IT2 students only (IT2 = T1 in E07-E09):
 1. DAgger from the wide teacher in the WIDE condition (4 iterations x 20 episodes).
 2. A teacher-labelled wide-condition dataset: 20 episodes driven by the teacher and
    20 by the DAgger student (seed s).
 3. Certified refit at rho = 0.999 on the training box (lam = 0) and on the
    lam = 0.25 box of E09 (g_max/g_min about 2.2), where E09 found the certificate
    almost free.
 4. Closed loop on the E07 episodes (seeds 2000-2019, training and wide conditions)
    for the free student and the two certified students.
run_reference() evaluates the wide teacher itself on the same episodes.
"""
import os, sys, warnings, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments")); warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from teacher import TeacherController
from baselines import DSLOuterPID
from distill import dagger, rollout, axis_data
from evaluate import evaluate
from e07_seeds import EVAL_SEEDS, make_env
from e09_box_sweep import box, refit

TEACHER_WIDE = os.path.join(ROOT, "models", "teacher_wide", "teacher_ppo_wide")
LAMS = [0.0, 0.25]


def run_seed(seed, out_dir):
    torch.set_num_threads(1)
    t0 = time.time()
    teacher = TeacherController(TEACHER_WIDE)
    env = make_env("wide")
    free, _ = dagger(env, teacher, type1=False, iters=4, eps_per_iter=20, seed=seed, log=lambda *a: None)
    rng = np.random.default_rng(9000 + seed)
    O, Y = [], []
    for k, actor in enumerate([teacher, free]):
        for e in range(20):
            o, y = rollout(env, actor, teacher, seed=900000 + seed * 1000 + k * 100 + e,
                           beta_teacher=1.0 if k == 0 else 0.0, rng=rng)
            O.append(o); Y.append(y)
    env.close()
    (Yxy, Uxy), (Yz, Uz) = axis_data(np.concatenate(O), np.concatenate(Y))
    data = {"xy": (Yxy, Uxy), "z": (Yz, Uz)}
    pid = DSLOuterPID()
    K_pid = {"xy": np.array([pid.kp[0], pid.kd[0], pid.ki[0]]), "z": np.array([pid.kp[2], pid.kd[2], pid.ki[2]])}
    ctls, fits = {"IT2W free": free}, []
    for lam in LAMS:
        _, verts = box(lam)
        ctls[f"IT2W box{lam:.2f}"], info = refit(free, data, verts, K_pid)
        for ax, d in info.items():
            fits.append(dict(seed=seed, lam=lam, axis=ax, **d))
    rows = []
    for cond in ["train", "wide"]:
        env = make_env(cond)
        for name, c in ctls.items():
            df = evaluate(env, c, EVAL_SEEDS, name)
            df["condition"] = cond; df["dseed"] = seed
            rows.append(df)
        env.close()
    pd.concat(rows).to_csv(os.path.join(out_dir, f"e10_eval_seed{seed}.csv"), index=False)
    pd.DataFrame(fits).to_csv(os.path.join(out_dir, f"e10_fits_seed{seed}.csv"), index=False)
    for name, c in ctls.items():
        tag = name.split()[1]
        torch.save({"xy": c.fis_xy.state_dict(), "z": c.fis_z.state_dict()},
                   os.path.join(out_dir, f"e10_it2w_{tag}_seed{seed}.pt"))
    return seed, time.time() - t0


def run_reference(out_dir):
    torch.set_num_threads(1)
    t = TeacherController(TEACHER_WIDE)
    rows = []
    for cond in ["train", "wide"]:
        env = make_env(cond)
        df = evaluate(env, t, EVAL_SEEDS, "Teacher wide (PPO)")
        df["condition"] = cond; df["dseed"] = -1
        rows.append(df)
        env.close()
    ev = pd.concat(rows)
    ev.to_csv(os.path.join(out_dir, "e10_eval_teacher_wide.csv"), index=False)
    return ev


def job(s, out_dir="e10"):
    if s == 0:
        run_reference(out_dir)
        return ("reference", 0.0)
    return run_seed(s, out_dir)
