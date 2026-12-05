"""E16: linguistic reading of the nine-rule certified students.

The x-y antecedents come from the NSGA-II structure (E06d) and are the same for
all five distillation seeds, so rule j has the same meaning in every seed and the
gains can be averaged. Labels: N (negative), Z (zero), P (positive).
Sign convention: e = reference - state, so e_p > 0 means the target lies ahead,
and e_p and e_v with the same sign mean that the error is growing (moving away).
Per rule: k_p, k_v, k_i (mean and SD over seeds), the damping ratio and natural
frequency of the double-integrator approximation, zeta = k_v / (2 sqrt(k_p)),
omega_n = sqrt(k_p), and the integral time T_i = k_p / k_i.
"""
import os, sys, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments")); warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from e06d_structure import build_fis
from e11_pareto_cl import structures
from e08_wide_cert import load_e07

LAB = ["N", "Z", "P"]


def xy_student(seed, e11_dir="e11"):
    f = build_fis(structures()["IT2 9 rules"])
    f.load_state_dict(torch.load(os.path.join(e11_dir, f"e11_xy_students_seed{seed}.pt"))["IT2 9 rules"])
    return f


def rule_table(seeds=range(1, 6)):
    rows = []
    for s in seeds:
        f = xy_student(s); d = f.describe()
        for j, k in enumerate(d["K"]):
            rows.append(dict(seed=s, rule=j, ip=j // f.mv, iv=j % f.mv, cp=d["cp"][j // f.mv], cv=d["cv"][j % f.mv],
                             kp=k[0], kv=k[1], ki=k[2]))
    R = pd.DataFrame(rows)
    t = R.groupby(["rule", "ip", "iv"]).agg(cp=("cp", "mean"), cv=("cv", "mean"), kp=("kp", "mean"), kp_sd=("kp", "std"),
                                            kv=("kv", "mean"), kv_sd=("kv", "std"), ki=("ki", "mean"), ki_sd=("ki", "std")).reset_index()
    t["ep_label"] = [LAB[i] for i in t.ip]; t["ev_label"] = [LAB[i] for i in t.iv]
    t["situation"] = np.where(t.ip == 1, "near target", np.where(t.iv == 1, "far, slow",
                              np.where(t.ip == t.iv, "far, moving away", "far, approaching")))
    t["zeta"] = t.kv / (2 * np.sqrt(t.kp)); t["omega_n"] = np.sqrt(t.kp); t["Ti_s"] = t.kp / t.ki
    return R, t


def effective_gains(seeds=range(1, 6), ep=np.linspace(-1.2, 1.2, 121), ev=np.linspace(-0.9, 0.9, 91)):
    EP, EV = np.meshgrid(ep, ev)
    Y = torch.tensor(np.stack([EP.ravel(), EV.ravel(), np.zeros(EP.size)], 1))
    KP, ZE = [], []
    for s in seeds:
        f = xy_student(s)
        with torch.no_grad():
            K = (f.weights(Y).numpy()[:, :, None] * f.K.numpy()[None]).sum(1)
        KP.append(K[:, 0].reshape(EP.shape)); ZE.append((K[:, 1] / (2 * np.sqrt(K[:, 0]))).reshape(EP.shape))
    return EP, EV, np.mean(KP, 0), np.mean(ZE, 0)


def z_centres(seeds=range(1, 6), e07_dir="e07"):
    rows = []
    for s in seeds:
        d = load_e07("IT2", s, e07_dir).fis_z.describe()
        rows.append(dict(seed=s, cp=np.round(d["cp"], 2).tolist(), cv=np.round(d["cv"], 2).tolist()))
    return pd.DataFrame(rows)
