"""E15 analysis: corrected students against the old runs and against the references.

1) Same student, same episodes, old normalisation (E07/E11/E13) versus corrected (E15):
   paired IAE difference and crash counts. This measures how much the earlier
   numbers moved.
2) The main comparisons of the paper recomputed from the corrected runs:
   regulation (E07 and E11 tables) and tracking (E13 table), with the
   unchanged teacher, PID and LQR runs as references.
Uncertainty: two-level bootstrap (distillation seeds, then episodes), as in E07.
"""
import glob, os
import numpy as np
import pandas as pd
from e07_analyse import hier_boot

E11_MAP = {"Linear 1 rule": "E11 Linear 1 rule", "IT2 4 rules": "E11 IT2 4 rules", "IT2 6 rules": "E11 IT2 6 rules",
           "IT2 9 rules": "E11 IT2 9 rules", "IT2 12 rules": "E11 IT2 12 rules", "IT2 16 rules": "E11 IT2 16 rules",
           "IT2 9 rules (E07)": "E11 IT2 9 rules (E07)"}


def load_new(e15_dir="e15"):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(e15_dir, "parts", "*.csv")))])


def load_old(e07_dir="e07", e11_dir="e11", e13_dir="e13"):
    e07 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(e07_dir, "e07_eval_seed*.csv")))])
    e07 = e07[e07.controller.isin(["IT2 certified", "T1 certified"])].assign(task="regulation")
    e11 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(e11_dir, "e11_eval_seed*.csv")))])
    e11 = e11.assign(controller=e11.controller.map(E11_MAP), task="regulation").dropna(subset=["controller"])
    e13 = pd.read_csv(os.path.join(e13_dir, "e13_eval.csv"))
    refs13 = e13[e13.dseed == -1]
    e13 = e13[e13.controller.isin(["IT2 certified", "IT2 9 rules", "Linear 1 rule"])]
    ref07 = pd.read_csv(os.path.join(e07_dir, "e07_eval_reference.csv")).assign(task="regulation")
    return pd.concat([e07, e11, e13]), ref07, refs13


def _pair(x, y, metric, keys):
    j = pd.merge(x[keys + [metric]], y[keys + [metric]], on=keys, suffixes=("_a", "_b")).dropna()
    j["d"] = j[metric + "_a"] - j[metric + "_b"]
    return j


def old_vs_new(new, old):
    rows = []
    for (ctl, task, cond), g in new.groupby(["controller", "task", "condition"]):
        o = old[(old.controller == ctl) & (old.task == task) & (old.condition == cond)]
        j = _pair(g, o, "iae", ["dseed", "seed"])
        mean, lo, hi = hier_boot(j[["dseed", "d"]])
        rows.append(dict(controller=ctl, task=task, condition=cond, n_pairs=len(j),
                         iae_old=j.iae_b.mean(), iae_new=j.iae_a.mean(), rel_pct=100 * mean / j.iae_b.mean(),
                         ci_lo=100 * lo / j.iae_b.mean(), ci_hi=100 * hi / j.iae_b.mean(),
                         max_abs_diff=j.d.abs().max(), crash_old=int(o.crash.sum()), crash_new=int(g.crash.sum()),
                         n_episodes=len(g)))
    return pd.DataFrame(rows)


def vs_reference(new, ref, ref_name, a, task, cond, metric="iae"):
    """Student a (5 seeds) against a single reference controller on the same episodes."""
    x = new[(new.controller == a) & (new.task == task) & (new.condition == cond)]
    y = ref[(ref.controller == ref_name) & (ref.condition == cond)]
    if "task" in y.columns:
        y = y[y.task == task]
    j = pd.merge(x[["dseed", "seed", metric]], y[["seed", metric]], on="seed", suffixes=("_a", "_b")).dropna()
    j["d"] = j[metric + "_a"] - j[metric + "_b"]
    mean, lo, hi = hier_boot(j[["dseed", "d"]])
    base = j[metric + "_b"].mean()
    return dict(a=a, b=ref_name, task=task, condition=cond, metric=metric, n_pairs=len(j),
                rel_pct=100 * mean / base, ci_lo=100 * lo / base, ci_hi=100 * hi / base,
                seeds_a_better=int((j.groupby("dseed").d.mean() < 0).sum()))


def vs_student(new, a, b, task, cond, metric="iae"):
    x = new[(new.controller == a) & (new.task == task) & (new.condition == cond)]
    y = new[(new.controller == b) & (new.task == task) & (new.condition == cond)]
    j = _pair(x, y, metric, ["dseed", "seed"])
    mean, lo, hi = hier_boot(j[["dseed", "d"]])
    base = j[metric + "_b"].mean()
    return dict(a=a, b=b, task=task, condition=cond, metric=metric, n_pairs=len(j),
                rel_pct=100 * mean / base, ci_lo=100 * lo / base, ci_hi=100 * hi / base,
                seeds_a_better=int((j.groupby("dseed").d.mean() < 0).sum()))
