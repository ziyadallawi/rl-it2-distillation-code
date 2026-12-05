"""E13: trajectory tracking with the existing controllers (no retraining).

Question: when the task is no longer regulation around a point, does the nonlinear
teacher (and its certified students) move further from the LQR front?
All controllers receive the same reference feed-forward a_ref inside the environment,
so only the feedback part differs. No controller was trained or tuned for tracking.

Trajectories (horizontal plane, height 1 m, start on the trajectory with its velocity):
  circle   : radius 0.5 m
  figure-8 : x = A sin(w t), y = (A/2) sin(2 w t), A = 0.6 m
each at a moderate period (6 s) and an aggressive period (3.5 s); episodes last 12 s.
Conditions: training and wide randomization (as E07), same 20 evaluation seeds.
Controllers: teacher, PID, the tuned LQR, the 45-member LQR family (for the front),
and the certified students of 5 distillation seeds (E07 9-rule IT2, E11 9-rule front
structure, E11 linear).
"""
import os, sys, warnings, time, copy
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments")); warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import config as C
from env_outer import OuterLoopQuadEnv
from evaluate import run_episode, metrics
from teacher import TeacherController
from baselines import DSLOuterPID
from student import StudentController
from distill import A_SCALE
from e07_seeds import EVAL_SEEDS
from e08_wide_cert import load_e07
from e06d_structure import build_fis
from e11_pareto_cl import structures, linear_fis
from e12_lqr import LinearOuter

EP_SEC = 12.0
H = 1.0


def traj(kind, period):
    w = 2 * np.pi / period
    if kind == "circle":
        R = 0.5
        def f(t):
            p = np.array([R * np.cos(w * t), R * np.sin(w * t), H])
            v = np.array([-R * w * np.sin(w * t), R * w * np.cos(w * t), 0.0])
            a = np.array([-R * w * w * np.cos(w * t), -R * w * w * np.sin(w * t), 0.0])
            return p, v, a
    else:
        A = 0.6
        def f(t):
            p = np.array([A * np.sin(w * t), 0.5 * A * np.sin(2 * w * t), H])
            v = np.array([A * w * np.cos(w * t), A * w * np.cos(2 * w * t), 0.0])
            a = np.array([-A * w * w * np.sin(w * t), -2 * A * w * w * np.sin(2 * w * t), 0.0])
            return p, v, a
    return f


TASKS = {f"{k}-{p}s": (k, p) for k in ["circle", "eight"] for p in [6.0, 3.5]}


def make_env(cond, task):
    ref = traj(*TASKS[task])
    if cond == "train":
        return OuterLoopQuadEnv(randomize=True, noise=True, reference=ref, episode_sec=EP_SEC), ref
    return OuterLoopQuadEnv(randomize=True, noise=True, reference=ref, episode_sec=EP_SEC,
                            dr=C.DR_WIDE, noise_scale=C.NOISE_SCALE_WIDE), ref


def evaluate_track(ctl, name, cond, task):
    env, ref = make_env(cond, task)
    p0, v0, _ = ref(0.0)
    rows = []
    for s in EVAL_SEEDS:
        log, crash, prm = run_episode(env, ctl, s, init=(p0, v0))
        m = metrics(log, crash)
        m.update(controller=name, seed=s, condition=cond, task=task)
        rows.append(m)
    env.close()
    return pd.DataFrame(rows)


def students(seed, e07_dir="e07", e11_dir="e11"):
    torch.set_num_threads(1)
    base = load_e07("IT2", seed, e07_dir)
    sd = torch.load(os.path.join(e11_dir, f"e11_xy_students_seed{seed}.pt"))
    f9 = build_fis(structures()["IT2 9 rules"]); f9.load_state_dict(sd["IT2 9 rules"])
    fl = linear_fis(); fl.load_state_dict(sd["Linear 1 rule"])
    return {"IT2 certified": base,
            "IT2 9 rules": StudentController(f9, copy.deepcopy(base.fis_z), A_SCALE),
            "Linear 1 rule": StudentController(fl, copy.deepcopy(base.fis_z), A_SCALE)}


def lqr_family():
    tune = pd.read_csv(os.path.join(ROOT, "results", "e12", "e12_tuning.csv"))
    tz = pd.read_csv(os.path.join(ROOT, "results", "e12", "e12_tuning_z.csv"))
    kz = tz.iloc[0][["kp", "kv", "kz"]].values.astype(float)
    fam = {}
    # the 18 x-y weightings that span the front region of E12c (q_p 30-300, q_z 1-10); 45 would double the cost
    tune = tune[tune.qp.isin([30, 100, 300]) & tune.qz.isin([1, 10])]
    for _, r in tune.iterrows():
        fam[f"LQR q=({int(r.qp)},{int(r.qv)},{int(r.qz)})"] = LinearOuter(r[["kp", "kv", "kz"]].values.astype(float), kz)
    best = tune.iloc[0]
    fam["LQR (tuned xy+z)"] = LinearOuter(best[["kp", "kv", "kz"]].values.astype(float), kz)
    return fam


def job(spec):
    """spec = (group, key, cond, task); returns a DataFrame. group: 'ref', 'lqr' or a seed number."""
    group, key, cond, task = spec
    torch.set_num_threads(1)
    if group == "ref":
        ctl = TeacherController(os.path.join(ROOT, "models", "teacher_ppo")) if key == "Teacher (PPO)" else DSLOuterPID()
        df = evaluate_track(ctl, key, cond, task); df["dseed"] = -1
    elif group == "lqr":
        df = evaluate_track(lqr_family()[key], key, cond, task); df["dseed"] = -1
    else:
        df = evaluate_track(students(group)[key], key, cond, task); df["dseed"] = group
    return df


def job_to_file(spec, out_dir="e13/parts"):
    """Runs one spec and writes its rows at once, so a restart loses at most the jobs in flight."""
    group, key, cond, task = spec
    path = os.path.join(out_dir, f"{task}_{cond}_{group}_{key}.csv".replace(" ", "_").replace("/", "-"))
    if os.path.exists(path):
        return path
    df = job(spec)
    df.to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    return path


def all_specs():
    specs = []
    for task in TASKS:
        for cond in ["train", "wide"]:
            specs += [("ref", "Teacher (PPO)", cond, task), ("ref", "PID", cond, task)]
            specs += [("lqr", k, cond, task) for k in lqr_family()]
            specs += [(s, k, cond, task) for s in range(1, 6)
                      for k in ["IT2 certified", "IT2 9 rules", "Linear 1 rule"]]
    return specs
