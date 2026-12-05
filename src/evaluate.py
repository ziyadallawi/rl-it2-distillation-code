"""Closed-loop evaluation of any outer controller on fixed seeds.

A controller is any object with reset() and __call__(obs) -> normalized action.
Metrics are computed on the true (noise-free) state stored in `info`.
"""
import numpy as np
import pandas as pd

import config as C

SETTLE_TOL = 0.10   # [m] position-error norm band for settling time


def run_episode(env, ctl, seed, params=None, init=None):
    opts = {}
    if params is not None:
        opts["params"] = params
    if init is not None:
        opts["init"] = init
    obs, _ = env.reset(seed=seed, options=opts or None)
    ctl.reset()
    log = dict(t=[], ep=[], a=[], pos=[], rpy=[])
    crash = False
    while True:
        a = ctl(obs)
        obs, r, term, trunc, info = env.step(a)
        log["t"].append(env.t)
        log["ep"].append(info["p_ref"] - info["pos"])
        log["a"].append(info["a_cmd"])
        log["pos"].append(info["pos"])
        log["rpy"].append(info["rpy"])
        if term:
            crash = True
        if term or trunc:
            break
    return {k: np.asarray(v) for k, v in log.items()}, crash, dict(env.params)


def metrics(log, crash):
    t, ep, a = log["t"], log["ep"], log["a"]
    en = np.linalg.norm(ep, axis=1)
    dt = 1.0 / C.OUTER_FREQ
    out = dict(crash=int(crash))
    if crash:
        out.update(rmse=np.nan, iae=np.nan, final_err=np.nan, settle=np.nan, effort=np.nan, smooth=np.nan)
        return out
    out["rmse"] = float(np.sqrt(np.mean(en ** 2)))
    out["iae"] = float(np.sum(en) * dt)
    out["final_err"] = float(np.mean(en[t >= t[-1] - 1.0]))          # last 1 s
    outside = np.where(en > SETTLE_TOL)[0]
    out["settle"] = float(t[outside[-1]]) if len(outside) else 0.0
    if len(outside) and outside[-1] == len(en) - 1:
        out["settle"] = np.nan                                          # never settled
    out["effort"] = float(np.mean(np.sum(a ** 2, axis=1)))             # mean ||a_cmd||^2 [m^2/s^4]
    out["smooth"] = float(np.mean(np.sum(np.diff(a, axis=0) ** 2, axis=1)))
    return out


def evaluate(env, ctl, seeds, name, params=None):
    rows = []
    for s in seeds:
        log, crash, prm = run_episode(env, ctl, s, params=params)
        m = metrics(log, crash)
        m.update(controller=name, seed=s, **{f"p_{k}": (v if np.isscalar(v) else float(np.linalg.norm(v)))
                                              for k, v in prm.items()})
        rows.append(m)
    return pd.DataFrame(rows)
