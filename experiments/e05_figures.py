"""E05: figures for Stage 2 results.

fig_learning_curve : PPO episode return vs. timesteps (results/e01_train_log.csv)
fig_regulation     : position-error norm and commanded acceleration, one
                     randomized episode (seed EVAL_SEEDS[0]), all controllers
fig_rules          : IT2 student rule gains k_p, k_v over the 3x3 grid (xy axis)
"""
import os, sys, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src")); warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import config as C
import ieee_fig as F
from env_outer import OuterLoopQuadEnv
from teacher import TeacherController
from baselines import DSLOuterPID
from evaluate import run_episode
from e04_evaluate import load_student

FIG = os.path.join(ROOT, "figures")

if __name__ == "__main__":
    torch.set_num_threads(1)
    F.apply()
    # learning curve
    lc = pd.read_csv(os.path.join(ROOT, "results", "e01_train_log.csv"))
    fig, ax = plt.subplots(figsize=(F.COL, 1.8))
    ax.plot(lc.timesteps / 1e6, lc.ep_rew_mean, color="k")
    ax.set_xlabel("Training steps ($\\times 10^6$)"); ax.set_ylabel("Mean episode return")
    F.save(fig, os.path.join(FIG, "fig_learning_curve"))

    # regulation episode
    ctls = {"Teacher (PPO)": TeacherController(os.path.join(ROOT, "models", "teacher_ppo")),
            "IT2-TSK": load_student("it2"), "T1-TSK": load_student("t1"), "PID": DSLOuterPID()}
    env = OuterLoopQuadEnv(randomize=True, noise=True)
    fig, axs = plt.subplots(2, 1, figsize=(F.COL, 3.0), sharex=True)
    for name, c in ctls.items():
        log, crash, prm = run_episode(env, c, C.EVAL_SEEDS[0])
        st = F.STYLES[name]
        axs[0].plot(log["t"], np.linalg.norm(log["ep"], axis=1), label=name, **st)
        axs[1].plot(log["t"], log["a"][:, 0], **st)
    env.close()
    axs[0].set_ylabel("$\\|e_p\\|$ (m)"); axs[0].legend(ncol=2, loc="upper right")
    axs[1].set_ylabel("$a_{x}^{\\mathrm{cmd}}$ (m/s$^2$)"); axs[1].set_xlabel("Time (s)")
    F.save(fig, os.path.join(FIG, "fig_regulation"))

    # rule gains of the IT2 student (xy)
    d = load_student("it2").fis_xy.describe()
    K = d["K"].reshape(3, 3, 3)
    fig, axs = plt.subplots(1, 3, figsize=(F.DCOL, 1.9))
    lab = ["N", "Z", "P"]
    for k, (ax, title) in enumerate(zip(axs, ["$k_p$", "$k_v$", "$k_i$"])):
        im = ax.imshow(K[:, :, k], cmap="viridis", origin="lower")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{K[i, j, k]:.1f}", ha="center", va="center", color="w", fontsize=7)
        ax.set_xticks(range(3)); ax.set_xticklabels(lab); ax.set_yticks(range(3)); ax.set_yticklabels(lab)
        ax.set_xlabel("$e_v$ set"); ax.set_ylabel("$e_p$ set"); ax.set_title(title); ax.grid(False)
    F.save(fig, os.path.join(FIG, "fig_rules_xy"))
    print("figures written")
