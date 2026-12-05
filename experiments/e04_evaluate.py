"""E04: closed-loop comparison and LMI certification.

Controllers: PPO teacher, IT2-TSK student, T1-TSK student, DSL PID.
30 seeds x {nominal, randomized}, measurement noise on.
LMI: parameter-dependent extended LMI over the uncertainty box
  xy: beta in [0.09, 0.13]  (E02 identification, +/- about 20 %), g in [0.72, 1.34]
  z : beta in [0.90, 1.00],                                       g in [0.72, 1.34]
with sigma = 1 (certificate valid in the unsaturated region).
Outputs: results/e04_eval.csv, results/e04_lmi.csv, results/e04_fidelity.csv
"""
import os, sys, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src")); warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import config as C
from env_outer import OuterLoopQuadEnv
from teacher import TeacherController
from baselines import DSLOuterPID
from student import StudentController
from distill import new_fis, A_SCALE
from evaluate import evaluate, run_episode
from lmi import vertices, best_rate_extended

T = 1.0 / C.OUTER_FREQ
G_RNG = (0.72, 1.34)
BETA_XY, BETA_Z = (0.09, 0.13), (0.90, 1.00)


def load_student(name):
    d = torch.load(os.path.join(ROOT, "models", f"student_{name}.pt"))
    fxy, fz = new_fis(d["type1"]), new_fis(d["type1"])
    fxy.load_state_dict(d["xy"]); fz.load_state_dict(d["z"])
    return StudentController(fxy, fz, A_SCALE)


if __name__ == "__main__":
    torch.set_num_threads(1)
    teacher = TeacherController(os.path.join(ROOT, "models", "teacher_ppo"))
    ctls = {"Teacher (PPO)": teacher, "IT2-TSK": load_student("it2"),
            "T1-TSK": load_student("t1"), "PID": DSLOuterPID()}
    frames = []
    for cond, rnd in [("nominal", False), ("randomized", True)]:
        env = OuterLoopQuadEnv(randomize=rnd, noise=True)
        for name, c in ctls.items():
            df = evaluate(env, c, C.EVAL_SEEDS, name)
            df["condition"] = cond
            frames.append(df)
        env.close()
    ev = pd.concat(frames)
    ev.to_csv(os.path.join(ROOT, "results", "e04_eval.csv"), index=False)

    # fidelity: student vs teacher actions on states visited by the student (randomized)
    env = OuterLoopQuadEnv(randomize=True, noise=True)
    fid = []
    for name in ["IT2-TSK", "T1-TSK"]:
        st = ctls[name]
        err = []
        for s in C.EVAL_SEEDS:
            obs, _ = env.reset(seed=s)
            while True:
                a_s = st(obs); a_t = teacher(obs)
                err.append((a_s - a_t) * A_SCALE)
                obs, r, term, trunc, _ = env.step(a_s)
                if term or trunc:
                    break
        err = np.array(err)
        fid.append(dict(student=name, rmse_xy=float(np.sqrt(np.mean(err[:, :2] ** 2))),
                        rmse_z=float(np.sqrt(np.mean(err[:, 2] ** 2)))))
    env.close()
    pd.DataFrame(fid).to_csv(os.path.join(ROOT, "results", "e04_fidelity.csv"), index=False)

    # LMI certification
    Vxy, Vz = vertices(T, BETA_XY, G_RNG), vertices(T, BETA_Z, G_RNG)
    pid = ctls["PID"]
    lmi = [dict(controller="PID", rho_xy=best_rate_extended(Vxy, [np.array([pid.kp[0], pid.kd[0], pid.ki[0]])]),
                rho_z=best_rate_extended(Vz, [np.array([pid.kp[2], pid.kd[2], pid.ki[2]])]))]
    for name in ["IT2-TSK", "T1-TSK"]:
        st = ctls[name]
        lmi.append(dict(controller=name, rho_xy=best_rate_extended(Vxy, st.fis_xy.gains()),
                        rho_z=best_rate_extended(Vz, st.fis_z.gains())))
    pd.DataFrame(lmi).to_csv(os.path.join(ROOT, "results", "e04_lmi.csv"), index=False)

    cols = ["crash", "rmse", "iae", "final_err", "settle", "effort", "smooth"]
    print(ev.groupby(["condition", "controller"])[cols].mean().round(4))
    print(pd.DataFrame(fid).round(4)); print(pd.DataFrame(lmi).round(5))
