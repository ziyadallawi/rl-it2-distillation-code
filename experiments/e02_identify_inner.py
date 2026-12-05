"""E02: identify the effective outer-loop actuator response a_cmd -> measured acceleration.

Nominal parameters, no noise, hover start. A small step in a_cmd (x or z axis)
is applied and the closed inner loop response is fitted with a first-order lag
per outer step: a[k+1] = (1-beta) a[k] + beta * theta * u[k].
Output: results/e02_inner_id.csv
"""
import os, sys, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src")); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import config as C
from env_outer import OuterLoopQuadEnv

rows = []
env = OuterLoopQuadEnv(randomize=False, noise=False)
for axis, amp in [(0, 0.5), (0, 1.0), (0, 2.0), (2, 0.5), (2, 1.0)]:
    env.reset(seed=0, options={"init": (C.TARGET, np.zeros(3))})
    u = np.zeros(3); u[axis] = amp / (C.A_MAX_XY if axis < 2 else C.A_MAX_Z)
    vel = [env._state()[3][axis]]
    for k in range(24):                          # 0.5 s
        _, _, _, _, info = env.step(u)
        vel.append(info["vel"][axis])
    acc = np.diff(vel) * C.OUTER_FREQ            # mean acceleration over each outer step
    best = None
    for beta in np.linspace(0.05, 1.0, 96):
        for theta in np.linspace(0.7, 1.3, 61):
            a = 0.0; sim = []
            for k in range(len(acc)):
                a = (1 - beta) * a + beta * theta * amp; sim.append(a)
            e = np.sum((np.array(sim) - acc) ** 2)
            if best is None or e < best[0]:
                best = (e, beta, theta)
    rows.append(dict(axis="xyz"[axis], amp=amp, beta=best[1], theta=best[2],
                     rms_fit=float(np.sqrt(best[0] / len(acc))), acc_final=float(acc[-6:].mean())))
env.close()
df = pd.DataFrame(rows); df.to_csv(os.path.join(ROOT, "results", "e02_inner_id.csv"), index=False)
print(df.round(3))
