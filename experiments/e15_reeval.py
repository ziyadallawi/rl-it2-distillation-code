"""E15: re-evaluation of the saved certified students with the corrected weight normalisation.

E14 found that the old normalisation f / (sum f + 1e-12) collapses to w = 0 far
from the rule centres. From E14 on, src/student.py computes the same weights in
the log domain (STABLE_NORM = True). No student is retrained or refitted here:
the saved E07 and E11 students fly the same episodes again.

  regulation : E07 certified IT2 and T1, and the E11 x-y structures (z from the
               E07 IT2 student), conditions train and wide, E07 evaluation seeds.
  tracking   : the three E13 students (IT2 certified, IT2 9 rules, Linear 1 rule),
               the four E13 trajectories, both conditions.
Teacher, PID and LQR do not use the fuzzy weights, so their earlier results stand.
The E07 free students were not saved, so the certification cost of E07 is not
re-measured here.
Each job writes its own file in e15/parts, so a restart loses only the jobs in flight.
"""
import os, sys, warnings, copy
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments")); warnings.filterwarnings("ignore")

import pandas as pd
import torch
import student
from student import StudentController
from distill import A_SCALE
from evaluate import evaluate
from e07_seeds import EVAL_SEEDS, make_env
from e08_wide_cert import load_e07
from e06d_structure import build_fis
from e11_pareto_cl import structures, linear_fis
import e13_tracking as E13

assert student.STABLE_NORM
E11_NAMES = ["Linear 1 rule", "IT2 4 rules", "IT2 6 rules", "IT2 9 rules", "IT2 12 rules",
             "IT2 16 rules", "IT2 9 rules (E07)"]


def regulation_ctls(seed, e07_dir="e07", e11_dir="e11"):
    base = {st: load_e07(st, seed, e07_dir) for st in ["IT2", "T1"]}
    out = {"IT2 certified": base["IT2"], "T1 certified": base["T1"]}
    sd = torch.load(os.path.join(e11_dir, f"e11_xy_students_seed{seed}.pt"))
    st = structures()
    for name in E11_NAMES:
        if name == "Linear 1 rule":
            f = linear_fis()
        elif name == "IT2 9 rules (E07)":
            f = copy.deepcopy(base["IT2"].fis_xy)
        else:
            f = build_fis(st[name])
        f.load_state_dict(sd[name])
        out["E11 " + name] = StudentController(f, copy.deepcopy(base["IT2"].fis_z), A_SCALE)
    return out


def job(spec):
    torch.set_num_threads(1)
    kind, seed, name, cond, task = spec
    if kind == "reg":
        env = make_env(cond)
        df = evaluate(env, regulation_ctls(seed)[name], EVAL_SEEDS, name)
        env.close()
        df["condition"] = cond; df["task"] = "regulation"
    else:
        df = E13.evaluate_track(E13.students(seed)[name], name, cond, task)
        df["task"] = task
    df["dseed"] = seed
    return df


def job_to_file(spec, out_dir="e15/parts"):
    path = os.path.join(out_dir, "_".join(str(s) for s in spec).replace(" ", "_").replace("(", "").replace(")", "") + ".csv")
    if os.path.exists(path):
        return path
    df = job(spec)
    df.to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    return path


def all_specs():
    specs = []
    reg_names = ["IT2 certified", "T1 certified"] + ["E11 " + n for n in E11_NAMES]
    for s in range(1, 6):
        for cond in ["train", "wide"]:
            specs += [("reg", s, n, cond, "regulation") for n in reg_names]
            specs += [("track", s, n, cond, t) for n in ["IT2 certified", "IT2 9 rules", "Linear 1 rule"]
                      for t in E13.TASKS]
    return specs
