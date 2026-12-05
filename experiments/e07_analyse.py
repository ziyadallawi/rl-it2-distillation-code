"""E07 analysis: IT2 versus T1 across distillation seeds.

Paired comparison on identical episodes (same distillation seed, evaluation
seed and condition). Uncertainty of the mean difference by a two-level
(hierarchical) bootstrap: resample distillation seeds, then episodes within
each drawn seed. Also a Wilcoxon signed-rank test on all pooled pairs and the
number of seeds whose mean difference favours IT2.
"""
import glob, os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

METRICS = ["iae", "final_err", "effort"]


def load(out_dir):
    ev = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(out_dir, "e07_eval_seed*.csv")))])
    ref = pd.read_csv(os.path.join(out_dir, "e07_eval_reference.csv"))
    fits = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(out_dir, "e07_fits_seed*.csv")))])
    return ev, ref, fits


def hier_boot(diff, B=10000, seed=0):
    """diff: DataFrame with columns dseed, d. Returns (mean, lo, hi) of the mean difference."""
    rng = np.random.default_rng(seed)
    groups = [g.d.values for _, g in diff.groupby("dseed")]
    k = len(groups)
    means = np.empty(B)
    for b in range(B):
        pick = rng.integers(k, size=k)
        means[b] = np.mean(np.concatenate([groups[i][rng.integers(len(groups[i]), size=len(groups[i]))]
                                           for i in pick]))
    return float(np.mean(diff.d)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired(ev, a, b, metric, cond):
    x = ev[(ev.controller == a) & (ev.condition == cond)].set_index(["dseed", "seed"])[metric]
    y = ev[(ev.controller == b) & (ev.condition == cond)].set_index(["dseed", "seed"])[metric]
    j = pd.concat([x.rename("a"), y.rename("b")], axis=1).dropna().reset_index()
    j["d"] = j.a - j.b
    return j


def compare(ev, pairs, conds=("train", "wide")):
    rows = []
    for a, b in pairs:
        for cond in conds:
            for m in METRICS:
                j = paired(ev, a, b, m, cond)
                mean, lo, hi = hier_boot(j)
                per_seed = j.groupby("dseed").d.mean()
                rows.append(dict(a=a, b=b, condition=cond, metric=m, n_pairs=len(j),
                                 mean_a=j.a.mean(), mean_b=j.b.mean(), mean_diff=mean,
                                 rel_diff_pct=100 * mean / j.b.mean(), ci_lo=lo, ci_hi=hi,
                                 p_wilcoxon=wilcoxon(j.d).pvalue if np.any(j.d != 0) else np.nan,
                                 seeds_a_better=int((per_seed < 0).sum()), n_seeds=len(per_seed)))
    return pd.DataFrame(rows)
