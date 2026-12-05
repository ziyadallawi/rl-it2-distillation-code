"""E19: neuro-fuzzy baseline after Gevaert et al. (2022), see src/anfis_gevaert.py.

Five distillation seeds (1-5, the same DAgger budget and schedule as the E07 students),
R = 4 and R = 9 rules per axis model. Regulation on the E07 evaluation episodes
(train and wide). Then, for each model: the output at zero error (a constant-consequent
model need not give u = 0 at the target, which would leave a steady offset), and whether
the stability certificate of this study can be applied at all.
"""
import os, sys, warnings, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments")); warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from teacher import TeacherController
from env_outer import OuterLoopQuadEnv
from evaluate import evaluate
from e07_seeds import EVAL_SEEDS, make_env
import anfis_gevaert as G

RULES = [4, 9]


def job(spec, out_dir="e19"):
    torch.set_num_threads(1)
    seed, R = spec
    path = os.path.join(out_dir, f"e19_eval_seed{seed}_R{R}.csv")
    if os.path.exists(path):
        return path
    t0 = time.time()
    teacher = TeacherController(os.path.join(ROOT, "models", "teacher_ppo"))
    env = OuterLoopQuadEnv(randomize=True, noise=True)
    st, hist = G.dagger(env, teacher, R, seed=seed)
    env.close()
    torch.save({"xy": st.fxy.state_dict(), "z": st.fz.state_dict()}, os.path.join(out_dir, f"e19_anfis_seed{seed}_R{R}.pt"))
    with torch.no_grad():
        u0 = [float(st.fxy(torch.zeros(1, 3, dtype=torch.float64))), float(st.fz(torch.zeros(1, 3, dtype=torch.float64)))]
    info = dict(seed=seed, rules=R, mse_xy=hist[-1]["mse_xy"], mse_z=hist[-1]["mse_z"], u0_xy=u0[0], u0_z=u0[1],
                pruned_terms=int((st.fxy.mask == 0).sum() + (st.fz.mask == 0).sum()), fit_s=time.time() - t0)
    pd.DataFrame([info]).to_csv(os.path.join(out_dir, f"e19_fit_seed{seed}_R{R}.csv"), index=False)
    name = f"ANFIS (Gevaert) {R} rules"
    rows = []
    for cond in ["train", "wide"]:
        e = make_env(cond)
        df = evaluate(e, st, EVAL_SEEDS, name); e.close()
        df["condition"] = cond; df["dseed"] = seed; df["task"] = "regulation"
        rows.append(df)
    pd.concat(rows).to_csv(path, index=False)
    return path


def all_specs():
    return [(s, R) for s in range(1, 6) for R in RULES]
