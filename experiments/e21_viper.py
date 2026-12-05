"""E21: decision-tree baseline after VIPER, see src/viper_tree.py.

Five seeds, tree depths {4, 6, 8} (at most 16, 64, 256 leaves per axis tree).
Regulation on the E07 evaluation episodes (train and wide).
"""
import os, sys, warnings, time, pickle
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
import viper_tree as V

DEPTHS = [4, 6, 8]
TUNE_SEEDS = list(range(3000, 3005))


def job(spec, out_dir="e21"):
    torch.set_num_threads(1)
    seed, depth = spec
    path = os.path.join(out_dir, f"e21_eval_seed{seed}_d{depth}.csv")
    if os.path.exists(path):
        return path
    t0 = time.time()
    teacher = TeacherController(os.path.join(ROOT, "models", "teacher_ppo"))
    env = OuterLoopQuadEnv(randomize=True, noise=True)
    tune_env = make_env("train")
    score = lambda c: float(evaluate(tune_env, c, TUNE_SEEDS, "tune").iae.fillna(10.0).mean())
    ctl, hist, best_it = V.viper(env, teacher, depth, score, seed=seed)
    env.close(); tune_env.close()
    with open(os.path.join(out_dir, f"e21_tree_seed{seed}_d{depth}.pkl"), "wb") as f:
        pickle.dump((ctl.txy, ctl.tz), f)
    pd.DataFrame([dict(seed=seed, depth=depth, chosen_iter=best_it, **h) for h in hist]).to_csv(
        os.path.join(out_dir, f"e21_fit_seed{seed}_d{depth}.csv"), index=False)
    name = f"VIPER tree depth {depth}"
    rows = []
    for cond in ["train", "wide"]:
        e = make_env(cond)
        df = evaluate(e, ctl, EVAL_SEEDS, name); e.close()
        df["condition"] = cond; df["dseed"] = seed; df["task"] = "regulation"
        rows.append(df)
    pd.concat(rows).to_csv(path, index=False)
    return path


def all_specs():
    return [(s, d) for s in range(1, 6) for d in DEPTHS]
