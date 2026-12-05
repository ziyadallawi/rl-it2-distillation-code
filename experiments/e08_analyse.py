"""E08 analysis: wide-box certified students against the E07 students, PID and the teacher.

All comparisons are paired on identical episodes (distillation seed, evaluation
seed, condition) and use the two-level bootstrap of e07_analyse.
"""
import glob, os
import numpy as np
import pandas as pd
from e07_analyse import compare

PAIRS = [("IT2 wide-cert", "IT2 certified"), ("T1 wide-cert", "T1 certified"),
         ("IT2 wide-cert", "T1 wide-cert"), ("IT2 wide-cert", "PID"),
         ("IT2 wide-cert", "Teacher (PPO)"), ("IT2 certified", "PID")]


def load(e07_dir, e08_dir):
    e07 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(e07_dir, "e07_eval_seed*.csv")))])
    e08 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(e08_dir, "e08_eval_seed*.csv")))])
    ref = pd.read_csv(os.path.join(e07_dir, "e07_eval_reference.csv"))
    seeds = sorted(e08.dseed.unique())
    # teacher and PID do not depend on the distillation seed: repeat them per seed for pairing
    ref = pd.concat([ref.assign(dseed=s) for s in seeds])
    ev = pd.concat([e07[e07.dseed.isin(seeds)], e08, ref], ignore_index=True)
    fits = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(e08_dir, "e08_fits_seed*.csv")))])
    return ev, fits


def run(e07_dir="e07", e08_dir="e08"):
    ev, fits = load(e07_dir, e08_dir)
    comp = compare(ev, PAIRS)
    comp.to_csv(os.path.join(e08_dir, "e08_comparisons.csv"), index=False)
    crashes = ev.groupby(["controller", "condition"]).crash.agg(["sum", "count"]).reset_index()
    crashes.to_csv(os.path.join(e08_dir, "e08_crashes.csv"), index=False)
    return ev, fits, comp, crashes
