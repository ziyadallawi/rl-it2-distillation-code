"""E20: TSK baseline after Araballi et al. (2026), see src/araballi_tsk.py.

Five seeds; per seed 80 teacher episodes (training condition), then N in {4, 8, 16}
rules with Gaussian and triangular sets. Regulation on the E07 evaluation episodes
(train and wide). Also recorded: the output at zero error (the affine consequents
need not give u = 0 at the target) and the interpretability metrics of the paper
(FRAD and ASG) on the training data.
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
import araballi_tsk as T

VARIANTS = [(N, mf) for N in [4, 8, 16] for mf in ["gauss", "tri"]]


def job(seed, out_dir="e20"):
    torch.set_num_threads(1)
    path = os.path.join(out_dir, f"e20_eval_seed{seed}.csv")
    if os.path.exists(path):
        return path
    t0 = time.time()
    teacher = TeacherController(os.path.join(ROOT, "models", "teacher_ppo"))
    env = OuterLoopQuadEnv(randomize=True, noise=True)
    (Yxy, Uxy), (Yz, Uz) = T.teacher_data(env, teacher, seed=seed)
    env.close()
    fits, ctls = [], {}
    for N, mf in VARIANTS:
        mxy = T.AraballiTSK(N, mf, seed=seed).fit(Yxy, Uxy)
        mz = T.AraballiTSK(N, mf, seed=seed).fit(Yz, Uz)
        name = f"TSK (Araballi) {N} rules {mf}"
        ctls[name] = T.AraballiController(mxy, mz)
        fits.append(dict(seed=seed, controller=name, rules=N, mf=mf,
                         mse_xy=float(np.mean((np.clip(mxy(Yxy), -4, 4) - Uxy) ** 2)),
                         mse_z=float(np.mean((np.clip(mz(Yz), -T.C.A_MAX_Z, T.C.A_MAX_Z) - Uz) ** 2)),
                         u0_xy=float(mxy(np.zeros((1, 3)))[0]), u0_z=float(mz(np.zeros((1, 3)))[0]),
                         frad_xy=mxy.frad(Yxy), asg_xy=mxy.asg(), n_xy=len(Yxy)))
    with open(os.path.join(out_dir, f"e20_models_seed{seed}.pkl"), "wb") as f:
        pickle.dump({k: (v.mxy, v.mz) for k, v in ctls.items()}, f)
    pd.DataFrame(fits).to_csv(os.path.join(out_dir, f"e20_fits_seed{seed}.csv"), index=False)
    rows = []
    for cond in ["train", "wide"]:
        e = make_env(cond)
        for name, c in ctls.items():
            df = evaluate(e, c, EVAL_SEEDS, name)
            df["condition"] = cond; df["dseed"] = seed; df["task"] = "regulation"
            rows.append(df)
        e.close()
    pd.concat(rows).to_csv(path, index=False)
    return path
