"""E17: z-axis student with a fixed antecedent grid, so that its rules can be read
linguistically like the x-y rules (decision of the author after E16, option B).

The E07 z antecedents were learned by gradient and differ strongly between
seeds. Here the z student uses the same 3 x 3 IT2 structure as the nine-rule
x-y student (NSGA-II front, E06d), with centres and widths scaled by a factor
s in {0.25, 0.35, 0.5, 0.75, 1.0} (the z initial box is smaller than the x-y box;
the first run used {0.5, 0.75, 1.0}, its best value lay on the edge, so the grid was extended). The scale
is chosen once for all seeds by the mean certified fit error, so every seed
shares the same rules. A one-rule (linear) z student is fitted as ablation.

Data: the same episodes as E11 (teacher and E07 IT2 student, training
condition, seeds 1100000+), z samples only. Fit: certified at rho = 0.999 on
the z box of the training condition (extended LMI, 25 alternations), only
unsaturated samples, as in E06/E11.
Evaluation: x-y from the E11 nine-rule student in every case, so the paired
comparison with E15 ("E11 IT2 9 rules", learned z of E07) isolates the z rules.
"""
import os, sys, warnings, copy, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments")); warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from teacher import TeacherController
from baselines import DSLOuterPID
from student import StudentController
from distill import rollout, axis_data, A_SCALE
from evaluate import evaluate
from stable_fit import design_matrix, normal_eq, constrained_fit, unconstrained_fit, g_step, mse
from e06b_constrained import VERTS, UMAX
from e06d_structure import build_fis
from e07_seeds import EVAL_SEEDS, make_env
from e08_wide_cert import load_e07, wide_init
from e11_pareto_cl import structures, linear_fis, RHO

SCALES = [0.25, 0.35, 0.5, 0.75, 1.0]


def z_structure(scale):
    x = list(structures()["IT2 9 rules"])
    x[2] *= scale; x[3] *= scale          # centres; widths follow the spacing in build_fis
    return x


def collect_z(seed):
    teacher = TeacherController(os.path.join(ROOT, "models", "teacher_ppo"))
    base = load_e07("IT2", seed, "e07")
    env = make_env("train")
    rng = np.random.default_rng(11000 + seed)
    O, Yl = [], []
    for k, actor in enumerate([teacher, base]):
        for e in range(20):
            o, y = rollout(env, actor, teacher, seed=1100000 + seed * 1000 + k * 100 + e,
                           beta_teacher=1.0 if k == 0 else 0.0, rng=rng)
            O.append(o); Yl.append(y)
    env.close()
    _, (Yz, Uz) = axis_data(np.concatenate(O), np.concatenate(Yl))
    return Yz, Uz


def fit_z(fis, Y, U, K_lin, K_pid):
    mask = np.abs(U) < 0.95 * UMAX["z"]
    H, g, c, n = normal_eq(design_matrix(fis, Y), U, mask)
    R = fis.K.shape[0]
    k0 = wide_init(H, g, c, VERTS["z"], RHO, K_lin, K_pid, R)
    K, hist = constrained_fit(H, g, c, VERTS["z"], RHO, np.tile(k0, (R, 1)), iters=25, tol=1e-4)
    with torch.no_grad():
        fis.K[:] = torch.tensor(K)
    return dict(rules=R, n=n, mse_free=mse(H, g, c, unconstrained_fit(H, g)), mse_cert=hist[-1],
                ok=g_step(VERTS["z"], K, RHO)[0])


def job_fit(seed, out_dir="e17"):
    torch.set_num_threads(1)
    t0 = time.time()
    Y, U = collect_z(seed)
    mask = np.abs(U) < 0.95 * UMAX["z"]
    K_lin, *_ = np.linalg.lstsq(Y[mask], U[mask], rcond=None)
    pid = DSLOuterPID()
    K_pid = np.array([pid.kp[2], pid.kd[2], pid.ki[2]])
    fits, sd = [], {}
    cands = {"Linear 1 rule": linear_fis()}
    cands.update({f"grid s={s}": build_fis(z_structure(s)) for s in SCALES})
    for name, f in cands.items():
        info = fit_z(f, Y, U, K_lin, K_pid)
        fits.append(dict(seed=seed, z_student=name, **info))
        sd[name] = f.state_dict()
    # reference: the learned E07 z student on the same data (no refit)
    base = load_e07("IT2", seed, "e07").fis_z
    H, g, c, n = normal_eq(design_matrix(base, Y), U, mask)
    fits.append(dict(seed=seed, z_student="E07 learned (no refit)", rules=9, n=n, mse_free=np.nan,
                     mse_cert=mse(H, g, c, base.K.detach().numpy().ravel()), ok=True))
    torch.save(sd, os.path.join(out_dir, f"e17_z_students_seed{seed}.pt"))
    pd.DataFrame(fits).to_csv(os.path.join(out_dir, f"e17_fits_seed{seed}.csv"), index=False)
    return seed, time.time() - t0


def load_z(seed, name, out_dir="e17"):
    sd = torch.load(os.path.join(out_dir, f"e17_z_students_seed{seed}.pt"))[name]
    f = linear_fis() if name == "Linear 1 rule" else build_fis(z_structure(float(name.split("=")[1])))
    f.load_state_dict(sd)
    return f


def xy_e11(seed):
    f = build_fis(structures()["IT2 9 rules"])
    f.load_state_dict(torch.load(os.path.join("e11", f"e11_xy_students_seed{seed}.pt"))["IT2 9 rules"])
    return f


def job_eval(spec, out_dir="e17"):
    """spec = (seed, z_name, cond). x-y is always the E11 nine-rule student."""
    torch.set_num_threads(1)
    seed, zname, cond = spec
    path = os.path.join(out_dir, "parts", f"{seed}_{zname}_{cond}.csv".replace(" ", "_").replace("=", ""))
    if os.path.exists(path):
        return path
    ctl = StudentController(xy_e11(seed), load_z(seed, zname, out_dir), A_SCALE)
    env = make_env(cond)
    df = evaluate(env, ctl, EVAL_SEEDS, "xy 9 rules + z " + zname)
    env.close()
    df["condition"] = cond; df["dseed"] = seed; df["task"] = "regulation"
    df.to_csv(path + ".tmp", index=False); os.replace(path + ".tmp", path)
    return path
