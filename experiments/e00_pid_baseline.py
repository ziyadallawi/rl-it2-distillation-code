"""E00: DSL position PID (as commanded acceleration) on the regulation task.

Two conditions on the same 30 seeds: nominal (no randomization) and
randomized (mass, inertia, thrust coefficient, wind). Noise is on in both.
Output: results/e00_pid.csv
"""
import os
import sys
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
warnings.filterwarnings("ignore")

import pandas as pd
import config as C
from env_outer import OuterLoopQuadEnv
from baselines import DSLOuterPID
from evaluate import evaluate

if __name__ == "__main__":
    frames = []
    for cond, rnd in [("nominal", False), ("randomized", True)]:
        env = OuterLoopQuadEnv(randomize=rnd, noise=True)
        df = evaluate(env, DSLOuterPID(), C.EVAL_SEEDS, "PID")
        df["condition"] = cond
        frames.append(df)
        env.close()
    out = pd.concat(frames)
    out.to_csv(os.path.join(ROOT, "results", "e00_pid.csv"), index=False)
    print(out.groupby("condition")[["crash", "rmse", "iae", "final_err", "settle", "effort"]]
          .agg(["mean", "std"]).round(4).T)
