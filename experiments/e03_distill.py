"""E03: DAgger distillation of the PPO teacher into IT2-TSK and T1-TSK students.

Plain distillation (no stability constraint yet). 3x3 rule grid per axis,
x and y share one student, z has its own.
Outputs: models/student_{it2,t1}.pt, results/e03_dagger_history.csv
"""
import os, sys, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src")); warnings.filterwarnings("ignore")

import pandas as pd
import torch
import config as C
from env_outer import OuterLoopQuadEnv
from teacher import TeacherController
from distill import dagger

ITERS, EPS = 6, 30

if __name__ == "__main__":
    torch.set_num_threads(1)
    teacher = TeacherController(os.path.join(ROOT, "models", "teacher_ppo"))
    env = OuterLoopQuadEnv(randomize=True, noise=True)
    rows = []
    for name, t1 in [("IT2", False), ("T1", True)]:
        st, hist = dagger(env, teacher, type1=t1, iters=ITERS, eps_per_iter=EPS, seed=C.TRAIN_SEED)
        torch.save({"xy": st.fis_xy.state_dict(), "z": st.fis_z.state_dict(), "type1": t1},
                   os.path.join(ROOT, "models", f"student_{name.lower()}.pt"))
        for h in hist:
            h["student"] = name
        rows += hist
    env.close()
    pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results", "e03_dagger_history.csv"), index=False)
    print(pd.DataFrame(rows).round(5))
