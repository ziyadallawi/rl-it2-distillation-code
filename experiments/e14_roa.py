"""E14: certified region of attraction under actuator saturation.

The E06/E07 certificate uses sigma = 1, so it holds only while no command
saturates. Here the saturation is handled with the usual sector bound:
for |u| <= U_MAX / sigma_min the saturated command is sat(u) = sigma u with
sigma in [sigma_min, 1]. The plant gain box becomes g in [0.72 sigma_min, 1.34].

For a fixed controller (rule gains K_j) and a given sigma_min, an SDP finds
parameter-dependent P_i (one per plant vertex) and a slack G such that
  1) the extended LMI holds for every plant vertex i and rule j (decay rate rho),
  2) the ellipsoid {x' P_i x <= 1} lies inside the sector-valid region:
       (K_j C) P_i^-1 (K_j C)' <= (U_MAX / sigma_min)^2   for every i, j,
  3) it lies inside the clip of the integral state: P_i^-1[z,z] <= Z_MAX^2.
Both 2) and 3) are Schur LMIs, linear in P_i, so they hold for every convex
combination P(lambda). The level set {x' P(lambda) x <= 1} is then invariant and
contained in the domain where the polytopic model is exact, so every state in it
converges. The intersection over the vertices of {x' P_i x <= 1} is contained in
{x' P(lambda) x <= 1} for every lambda, so it is a region of attraction valid
for every plant in the box. The fuzzy weights are convex, so |u| <= max_j |K_j y|
and constraint 2) per rule covers the fuzzy controller.

Objective: the largest scale s such that the corners of s * (training initial
box) lie in that intersection (state x = [z, e_p, e_v, a] with z = a = 0).
Training box per axis: e_p in +/-1.0, e_v in +/-0.5 (x-y); +/-0.5, +/-0.3 (z).
s >= 1 means the whole training initial box is certified.

An empirical check runs the same per-axis discrete model with the true
saturation and the clip of z, at the four plant vertices, with the actual
fuzzy controller, and finds the largest scale of the box that converges.
"""
import os, sys, itertools, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments")); warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import cvxpy as cp
import torch
import config as C
from lmi import C_OUT, vertices, plant_vertex
from distill import new_fis
from baselines import DSLOuterPID

T = 1.0 / C.OUTER_FREQ
RHO = 0.9999
BETA = {"xy": (0.09, 0.13), "z": (0.90, 1.00)}
G_RNG = (0.72, 1.34)
UMAX = {"xy": C.A_MAX_XY, "z": C.A_MAX_Z}
BOX = {"xy": (1.0, 0.5), "z": (0.5, 0.3)}          # (e_p, e_v) half-widths of the initial box
SIGMAS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
LQR = {"xy": np.array([16.354075123575225, 7.618048173237377, 0.9191508795084214]),
       "z": np.array([31.097219744020418, 11.755935873301281, 8.728230313739127])}


def corners(ax):
    p, v = BOX[ax]
    return [np.array([0.0, p, v, 0.0]), np.array([0.0, p, -v, 0.0])]   # +/- symmetric


def roa_scale(K, ax, sig, rho=RHO, solver="CLARABEL"):
    """Largest certified scale s of the training initial box (np.nan if infeasible)."""
    verts = vertices(T, BETA[ax], (G_RNG[0] * sig, G_RNG[1]))
    n = 4
    G = cp.Variable((n, n))
    Ps = [cp.Variable((n, n), symmetric=True) for _ in verts]
    t = cp.Variable()
    ub = UMAX[ax] / sig
    ez = np.array([[1.0, 0, 0, 0]])
    cons = []
    for (A, B), P in zip(verts, Ps):
        cons.append(P >> 1e-6 * np.eye(n))
        for k in K:
            kc = np.atleast_2d(k) @ C_OUT
            Acl = A + B @ kc
            M = cp.bmat([[rho ** 2 * P - 1e-9 * np.eye(n), Acl.T @ G.T], [G @ Acl, G + G.T - P]])
            cons.append(0.5 * (M + M.T) >> 0)
            S = cp.bmat([[np.array([[ub ** 2]]), kc], [kc.T, P]])
            cons.append(0.5 * (S + S.T) >> 0)
        Sz = cp.bmat([[np.array([[C.Z_MAX ** 2]]), ez], [ez.T, P]])
        cons.append(0.5 * (Sz + Sz.T) >> 0)
        for x0 in corners(ax):
            cons.append(cp.quad_form(x0, P) <= t)
    prob = cp.Problem(cp.Minimize(t), cons)
    try:
        prob.solve(solver=solver)
    except Exception:
        return np.nan
    if prob.status not in ("optimal", "optimal_inaccurate") or t.value is None or t.value <= 0:
        return np.nan
    return float(1.0 / np.sqrt(t.value))


def roa_scale_gs(K, ax, tau, rho=RHO, solver="CLARABEL"):
    """Generalized sector condition (deadzone psi(v) = v - sat(v)), no sector box on g.

    Closed loop: x+ = Acl_ij x - B_i psi,  Acl_ij = A_i + B_i K_j C.
    For x in S(H) = {|(K_j C - H) x| <= U_MAX}:  psi (psi - H x) <= 0.
    With the S-procedure multiplier tau > 0 and N_i = tau H_i, the decrease of
    V = x' P(lambda) x follows from the extended LMI, for every vertex i and rule j,
        [[rho^2 P_i, -N_i',  Acl_ij' G'],
         [-N_i,      2 tau,  -B_i' G' ],
         [G Acl_ij,  -G B_i, G + G' - P_i]] >= 0,
    and {x' P_i x <= 1} inside S(H_i):  [[P_i, (K_j C - N_i/tau)'], [., U_MAX^2]] >= 0.
    Everything is linear in (P_i, N_i, G) for a fixed tau, so tau is found by a line search.
    """
    verts = vertices(T, BETA[ax], G_RNG)
    n = 4
    G = cp.Variable((n, n))
    Ps = [cp.Variable((n, n), symmetric=True) for _ in verts]
    Ns = [cp.Variable((1, n)) for _ in verts]
    t = cp.Variable()
    ez = np.array([[1.0, 0, 0, 0]])
    cons = []
    for (A, B), P, N in zip(verts, Ps, Ns):
        cons.append(P >> 1e-6 * np.eye(n))
        for k in K:
            kc = np.atleast_2d(k) @ C_OUT
            Acl = A + B @ kc
            M = cp.bmat([[rho ** 2 * P - 1e-9 * np.eye(n), -N.T, Acl.T @ G.T],
                         [-N, np.array([[2 * tau]]), -B.T @ G.T],
                         [G @ Acl, -G @ B, G + G.T - P]])
            cons.append(0.5 * (M + M.T) >> 0)
            r = kc - N / tau
            S = cp.bmat([[P, r.T], [r, np.array([[UMAX[ax] ** 2]])]])
            cons.append(0.5 * (S + S.T) >> 0)
        Sz = cp.bmat([[np.array([[C.Z_MAX ** 2]]), ez], [ez.T, P]])
        cons.append(0.5 * (Sz + Sz.T) >> 0)
        for x0 in corners(ax):
            cons.append(cp.quad_form(x0, P) <= t)
    prob = cp.Problem(cp.Minimize(t), cons)
    try:
        prob.solve(solver=solver)
    except Exception:
        return np.nan
    if prob.status not in ("optimal", "optimal_inaccurate") or t.value is None or t.value <= 0:
        return np.nan
    return float(1.0 / np.sqrt(t.value))


TAUS = list(np.logspace(-4, 1, 11))


# ------------------------------------------------------------------ empirical check
def make_ctl(fis_or_K, stable=True):
    """Numpy version of the controller u(y) for batched simulation."""
    if isinstance(fis_or_K, np.ndarray):
        k = fis_or_K.ravel()
        return lambda y: y @ k
    fis = fis_or_K
    with torch.no_grad():
        K = fis.K.numpy().copy()
        cpp, cvv = fis.cp.numpy().copy(), fis.cv.numpy().copy()
        sp_lo, sp_hi, sv_lo, sv_hi = [t.numpy().copy() for t in fis.widths()]
        a = float(torch.sigmoid(fis.raw_alpha))

    def f(y):
        dp2 = (y[:, 0:1] - cpp) ** 2
        dv2 = (y[:, 1:2] - cvv) ** 2
        l_lo = (-dp2 / (2 * sp_lo ** 2))[:, :, None] + (-dv2 / (2 * sv_lo ** 2))[:, None, :]
        l_hi = (-dp2 / (2 * sp_hi ** 2))[:, :, None] + (-dv2 / (2 * sv_hi ** 2))[:, None, :]
        if stable:
            lf = np.logaddexp(np.log(a) + l_lo, np.log(1 - a) + l_hi).reshape(len(y), -1)
            w = np.exp(lf - lf.max(1, keepdims=True)); w = w / w.sum(1, keepdims=True)
        else:
            w = (a * np.exp(l_lo) + (1 - a) * np.exp(l_hi)).reshape(len(y), -1)
            w = w / (w.sum(1, keepdims=True) + 1e-12)
        return np.einsum("nr,nr->n", w, y @ K.T)
    return f


def converges(ctl, ax, scale, sec=300.0):
    """Batch simulation of the per-axis model with the true saturation and clip of z,
    at the four plant vertices, from the corners of scale * (initial box).
    Converged: final |e_p|, |e_v| below 1e-4 (the slow mode is the integral, time constant ~20 s)."""
    X0 = np.stack([scale * c for c in corners(ax)] + [-scale * c for c in corners(ax)])
    VS = [plant_vertex(T, b, g) for b, g in itertools.product(BETA[ax], G_RNG)]
    A = np.concatenate([np.repeat(Av[None], len(X0), 0) for Av, _ in VS])
    Bv = np.concatenate([np.repeat(Bm[:, 0][None], len(X0), 0) for _, Bm in VS])
    x = np.tile(X0, (len(VS), 1))
    for k in range(int(sec / T)):
        u = np.clip(ctl(x @ C_OUT.T), -UMAX[ax], UMAX[ax])
        x = np.einsum("nij,nj->ni", A, x) + u[:, None] * Bv
        x[:, 0] = np.clip(x[:, 0], -C.Z_MAX, C.Z_MAX)
        if k % 480 == 0 and (not np.all(np.isfinite(x)) or np.abs(x).max() > 1e4):
            return False
    return bool(np.abs(x[:, 1:3]).max() < 1e-4)


def empirical_scale(ctl, ax, smax=20.0):
    """Largest scale (bisection on [0, smax]) for which the model converges; smax if always."""
    if converges(ctl, ax, smax):
        return smax
    lo, hi = 0.0, smax
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        if converges(ctl, ax, mid):
            lo = mid
        else:
            hi = mid
    return lo


# ------------------------------------------------------------------ controllers
def controllers(seed, e07_dir="e07", e11_dir="e11"):
    out = {}
    for st, t1 in [("IT2 9 rules", False), ("T1 9 rules", True)]:
        d = torch.load(os.path.join(e07_dir, f"e07_{'t1' if t1 else 'it2'}_cert_seed{seed}.pt"))
        fxy, fz = new_fis(t1), new_fis(t1)
        fxy.load_state_dict(d["xy"]); fz.load_state_dict(d["z"])
        out[st] = {"xy": fxy, "z": fz}
    from e11_pareto_cl import linear_fis
    d11 = torch.load(os.path.join(e11_dir, f"e11_xy_students_seed{seed}.pt"))
    lin = linear_fis(); lin.load_state_dict(d11["Linear 1 rule"])
    out["Linear 1 rule"] = {"xy": lin}
    return out


def fixed_controllers():
    pid = DSLOuterPID()
    kpid = {"xy": np.array([pid.kp[0], pid.kd[0], pid.ki[0]]), "z": np.array([pid.kp[2], pid.kd[2], pid.ki[2]])}
    return {"PID": kpid, "LQR (tuned)": LQR}


def rule_gains(c):
    return [c.ravel()] if isinstance(c, np.ndarray) else list(c.K.detach().numpy())


def job(spec):
    """spec = (seed or None, name, axis). Returns a list of rows."""
    torch.set_num_threads(1)
    seed, name, ax = spec
    c = fixed_controllers()[name][ax] if seed is None else controllers(seed)[name][ax]
    K = rule_gains(c)
    rows = []
    for sig in SIGMAS:
        rows.append(dict(seed=seed if seed is not None else 0, controller=name, axis=ax, sigma_min=sig,
                         cert_scale=roa_scale(K, ax, sig)))
    gs = {tau: roa_scale_gs(K, ax, tau) for tau in TAUS}
    best = max(gs, key=lambda k: -1 if np.isnan(gs[k]) else gs[k])
    emp = empirical_scale(make_ctl(c), ax)
    emp_old = empirical_scale(make_ctl(c, stable=False), ax) if not isinstance(c, np.ndarray) else emp
    for r in rows:
        r["gs_scale"] = gs[best]; r["gs_tau"] = best; r["emp_scale"] = emp; r["emp_scale_old_norm"] = emp_old
    return rows


def all_specs():
    specs = [(None, n, ax) for n in ["PID", "LQR (tuned)"] for ax in ["xy", "z"]]
    for s in range(1, 6):
        for n in ["IT2 9 rules", "T1 9 rules"]:
            specs += [(s, n, "xy"), (s, n, "z")]
        specs.append((s, "Linear 1 rule", "xy"))
    return specs
