"""Stability-constrained fitting of the TSK consequents (the core of E06).

For fixed antecedents (centres, widths, FOU), the student output is linear in
the rule gains:  u = sum_j w_j(y) K_j y = Phi(y) k,  k = vec(K) (R x 3, row-major).
Least squares fit to the teacher is therefore a convex quadratic in k.

The extended LMI of lmi.robust_extended,
    [[rho^2 P_i - eps I,  (A_i + B_i K_j C)^T G^T],
     [G (A_i + B_i K_j C), G + G^T - P_i        ]]  >= 0,
is linear in (K, P_i) when G is fixed, and linear in (G, P_i) when K is fixed.
So the fit alternates two convex problems:
    K-step: min ||Phi k - U||^2 + lam ||k - k_ref||^2  s.t. LMIs (G fixed)
    G-step: find G, P_i satisfying the LMIs for the current K.
The K-step keeps the previous K feasible (it satisfies the LMIs with the
current G), so the fit error never increases from one iteration to the next.
"""
import itertools
import numpy as np
import cvxpy as cp
import torch

from lmi import C_OUT


def design_matrix(fis, Y):
    """Phi (N, 3R) such that u = Phi @ vec(K)."""
    with torch.no_grad():
        W = fis.weights(torch.tensor(Y, dtype=torch.float64)).numpy()
    R = W.shape[1]
    return (W[:, :, None] * Y[:, None, :]).reshape(len(Y), 3 * R)


def normal_eq(Phi, U, mask=None):
    if mask is not None:
        Phi, U = Phi[mask], U[mask]
    n = len(U)
    return Phi.T @ Phi / n, Phi.T @ U / n, float(U @ U / n), n


def _lmi_blocks(verts, K_list, G, Ps, rho, eps):
    n = verts[0][0].shape[0]
    cons = []
    for (A, B), P in zip(verts, Ps):
        for K in K_list:
            Acl = A + B @ K @ C_OUT          # K is (1, 3): cvxpy expression or array
            M = cp.bmat([[rho ** 2 * P - eps * np.eye(n), Acl.T @ G.T],
                         [G @ Acl, G + G.T - P]])
            cons.append(0.5 * (M + M.T) >> 0)
    return cons


def g_step(verts, K, rho, eps=1e-7, solver="CLARABEL"):
    """Feasible (G, P_i) for fixed gains K (R x 3). Returns (ok, G)."""
    n = verts[0][0].shape[0]
    G = cp.Variable((n, n))
    Ps = [cp.Variable((n, n), symmetric=True) for _ in verts]
    cons = [P >> np.eye(n) for P in Ps]
    cons += _lmi_blocks(verts, [np.atleast_2d(k) for k in K], G, Ps, rho, eps)
    prob = cp.Problem(cp.Minimize(0), cons)
    try:
        prob.solve(solver=solver)
    except Exception:
        return False, None
    ok = prob.status in ("optimal", "optimal_inaccurate")
    return ok, (G.value if ok else None)


def k_step(H, g, verts, G, rho, R, k_ref=None, lam=0.0, ridge=1e-8, eps=1e-7, solver="CLARABEL"):
    """Constrained least squares in k for fixed G. Returns (ok, K (R x 3))."""
    n = verts[0][0].shape[0]
    k = cp.Variable(3 * R)
    Ps = [cp.Variable((n, n), symmetric=True) for _ in verts]
    Kr = [cp.reshape(k[3 * j:3 * j + 3], (1, 3), order="C") for j in range(R)]
    Hs = 0.5 * (H + H.T) + ridge * np.eye(3 * R)
    obj = cp.quad_form(k, cp.psd_wrap(Hs)) - 2 * g @ k
    if k_ref is not None and lam > 0:
        obj = obj + lam * cp.sum_squares(k - k_ref)
    cons = [P >> np.eye(n) for P in Ps]
    cons += _lmi_blocks(verts, Kr, G, Ps, rho, eps)
    prob = cp.Problem(cp.Minimize(obj), cons)
    try:
        prob.solve(solver=solver)
    except Exception:
        return False, None
    ok = prob.status in ("optimal", "optimal_inaccurate")
    return ok, (k.value.reshape(R, 3) if ok else None)


def mse(H, g, c, K):
    k = K.reshape(-1)
    return float(k @ H @ k - 2 * g @ k + c)


def constrained_fit(H, g, c, verts, rho, K_init, iters=8, tol=1e-6, log=None):
    """Alternate G- and K-steps from a feasible K_init. Returns (K, history)."""
    R = K_init.shape[0]
    K = K_init.copy()
    ok, G = g_step(verts, K, rho)
    if not ok:
        raise ValueError("K_init is not certified at this rho")
    hist = [mse(H, g, c, K)]
    for it in range(iters):
        ok, Kn = k_step(H, g, verts, G, rho, R)
        if not ok:
            break
        okg, Gn = g_step(verts, Kn, rho)
        if not okg:            # numerical edge: keep the last certified pair
            break
        K, G = Kn, Gn
        hist.append(mse(H, g, c, K))
        if log:
            log(f"  iter {it}: mse {hist[-1]:.5f}")
        if hist[-2] - hist[-1] < tol * max(1.0, hist[-2]):
            break
    return K, hist


def unconstrained_fit(H, g, ridge=1e-8):
    R3 = len(g)
    return np.linalg.solve(H + ridge * np.eye(R3), g).reshape(-1, 3)
