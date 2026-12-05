"""E06c: closed-loop evaluation of the certified students.

Controllers (same 30 seeds as E04, nominal and randomized, noise on):
  Teacher (PPO), IT2-TSK free (E03), IT2-TSK certified, T1-TSK certified, PID.
Certified students use the antecedents of E03 and the consequents of E06b at
the chosen decay target. Fidelity: RMS of (student - teacher) acceleration on
states visited by the student (randomized condition).
Paired Wilcoxon signed-rank tests (same seeds) on IAE and final error.
"""
import os, sys, warnings, copy
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments")); warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
import config as C
from env_outer import OuterLoopQuadEnv
from teacher import TeacherController
from baselines import DSLOuterPID
from student import StudentController
from distill import A_SCALE
from evaluate import evaluate
from e04_evaluate import load_student


def certified_student(stype, gains, rho):
    st = load_student(stype)
    fxy, fz = copy.deepcopy(st.fis_xy), copy.deepcopy(st.fis_z)
    pick = {g["axis"]: g["K"] for g in gains
            if g["student"] == stype and g["fit"] == f"certified rho={rho}"}
    with torch.no_grad():
        fxy.K[:] = torch.tensor(pick["xy"]); fz.K[:] = torch.tensor(pick["z"])
    return StudentController(fxy, fz, A_SCALE)


def fidelity(student, teacher, seeds):
    env = OuterLoopQuadEnv(randomize=True, noise=True)
    err = []
    for s in seeds:
        obs, _ = env.reset(seed=s)
        while True:
            a_s = student(obs); a_t = teacher(obs)
            err.append((a_s - a_t) * A_SCALE)
            obs, r, term, trunc, _ = env.step(a_s)
            if term or trunc:
                break
    env.close()
    err = np.array(err)
    return float(np.sqrt(np.mean(err[:, :2] ** 2))), float(np.sqrt(np.mean(err[:, 2] ** 2)))


def run(gains, rho, out_dir):
    torch.set_num_threads(1)
    teacher = TeacherController(os.path.join(ROOT, "models", "teacher_ppo"))
    ctls = {"Teacher (PPO)": teacher,
            "IT2-TSK free": load_student("it2"),
            "IT2-TSK certified": certified_student("it2", gains, rho),
            "T1-TSK certified": certified_student("t1", gains, rho),
            "PID": DSLOuterPID()}
    frames = []
    for cond, rnd in [("nominal", False), ("randomized", True)]:
        env = OuterLoopQuadEnv(randomize=rnd, noise=True)
        for name, c in ctls.items():
            df = evaluate(env, c, C.EVAL_SEEDS, name)
            df["condition"] = cond
            frames.append(df)
        env.close()
    ev = pd.concat(frames)
    ev.to_csv(os.path.join(out_dir, "e06c_eval.csv"), index=False)
    fid = [dict(controller=n, rmse_xy=f[0], rmse_z=f[1]) for n in
           ["IT2-TSK free", "IT2-TSK certified", "T1-TSK certified"]
           for f in [fidelity(ctls[n], teacher, C.EVAL_SEEDS)]]
    pd.DataFrame(fid).to_csv(os.path.join(out_dir, "e06c_fidelity.csv"), index=False)
    tests = []
    for cond in ["nominal", "randomized"]:
        e = ev[ev.condition == cond]
        for a, b in [("IT2-TSK certified", "Teacher (PPO)"), ("IT2-TSK certified", "PID"),
                     ("IT2-TSK certified", "T1-TSK certified"), ("IT2-TSK certified", "IT2-TSK free")]:
            for m in ["iae", "final_err"]:
                x = e[e.controller == a].sort_values("seed")[m].values
                y = e[e.controller == b].sort_values("seed")[m].values
                ok = ~(np.isnan(x) | np.isnan(y))
                p = wilcoxon(x[ok], y[ok]).pvalue if ok.sum() > 5 and np.any(x[ok] != y[ok]) else np.nan
                tests.append(dict(condition=cond, a=a, b=b, metric=m, median_a=np.median(x[ok]),
                                  median_b=np.median(y[ok]), p=p, n=int(ok.sum())))
    pd.DataFrame(tests).to_csv(os.path.join(out_dir, "e06c_wilcoxon.csv"), index=False)
    return ev, pd.DataFrame(fid), pd.DataFrame(tests)
