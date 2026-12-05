"""LMI stability analysis of the per-axis outer loop with a fuzzy (polytopic) controller.

Per-axis discrete model at the outer rate T (regulation, e = ref - y):
    state x = [z, e_p, e_v, a]      (a = achieved acceleration of the vehicle)
    z+   = z + T e_p
    e_p+ = e_p + T e_v - T^2/2 a
    e_v+ = e_v - T a
    a+   = (1-beta) a + beta * g * u,      g = theta * sigma
u = K y with y = [e_p, e_v, z] (the controller does not measure a).
theta : effective gain uncertainty (mass, thrust coefficient, drag)
sigma : sector bound of the actuator saturation, valid while |u| <= U_MAX/sigma_min
beta  : lag of the inner attitude loop (identified in E02)

The uncertain plant is an IT2 T-S model whose vertices are the extreme values of
(beta, g). A fuzzy controller with linear consequents K_j gives the closed loop
    x+ = sum_i sum_j h_i w_j (A_i + B_i K_j C) x.
Sufficient (membership-function-independent) condition: a common P > 0 with
    (A_i + B_i K_j C)^T P (A_i + B_i K_j C) - rho^2 P < 0   for all i, j.
"""
import itertools
import numpy as np
import cvxpy as cp

# y = C x : maps state [z, e_p, e_v, a] to the measured controller input [e_p, e_v, z]
C_OUT = np.array([[0, 1, 0, 0],
                  [0, 0, 1, 0],
                  [1, 0, 0, 0]], dtype=float)


def plant_vertex(T, beta, g):
    A = np.array([[1, T, 0, 0],
                  [0, 1, T, -T * T / 2],
                  [0, 0, 1, -T],
                  [0, 0, 0, 1 - beta]], dtype=float)
    B = np.array([[0], [0], [0], [beta * g]], dtype=float)
    return A, B


def vertices(T, beta_rng, g_rng):
    return [plant_vertex(T, b, g) for b, g in itertools.product(beta_rng, g_rng)]


def common_lyapunov(verts, gains, rho=0.9999, eps=1e-7, solver="CLARABEL"):
    """Feasibility of a common P for all plant vertices and controller rules.

    gains: list of 1x3 arrays K_j acting on y = [e_p, e_v, z].
    Returns (feasible: bool, P or None).
    """
    n = verts[0][0].shape[0]
    P = cp.Variable((n, n), symmetric=True)
    cons = [P >> np.eye(n)]                                         # normalization
    for (A, B), K in itertools.product(verts, gains):
        Acl = A + B @ np.atleast_2d(K) @ C_OUT
        M = cp.bmat([[rho ** 2 * P - eps * np.eye(n), Acl.T @ P], [P @ Acl, P]])  # Schur form
        cons.append(0.5 * (M + M.T) >> 0)
    prob = cp.Problem(cp.Minimize(0), cons)
    try:
        prob.solve(solver=solver)
    except Exception:
        return False, None
    ok = prob.status in ("optimal", "optimal_inaccurate")
    return ok, (P.value if ok else None)


def best_rate(verts, gains, lo=0.5, hi=0.9999, iters=18):
    """Smallest contraction rate rho (bisection) for which the LMIs are feasible.

    Returns np.nan if not feasible at rho = hi (0.9999 by default).
    """
    ok, _ = common_lyapunov(verts, gains, rho=hi)
    if not ok:
        return np.nan
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        ok, _ = common_lyapunov(verts, gains, rho=mid)
        if ok:
            hi = mid
        else:
            lo = mid
    return hi


def robust_extended(verts, gains, rho=0.9999, eps=1e-7, solver="CLARABEL"):
    """Parameter-dependent Lyapunov test (extended LMI with slack matrix G).

    The plant parameters (beta, g) are constant during a flight, so the
    Lyapunov matrix may depend on them: P(lambda) = sum_i lambda_i P_i.
    It must not depend on the controller rule weights w_j, which change with
    the state. For every plant vertex i and rule j:
        [[rho^2 P_i - eps I,  Acl_ij^T G^T],
         [G Acl_ij,           G + G^T - P_i]]  >= 0,   P_i >= I.
    Summing with weights lambda_i w_j gives the same LMI for any convex
    combination, which implies Acl^T P(lambda) Acl < rho^2 P(lambda).
    Note on the vertex set: (beta, beta*g) over the box of (beta, g) is the
    convex quadrilateral spanned by the four corner images, so the vertex
    enumeration covers every admissible plant exactly.
    """
    n = verts[0][0].shape[0]
    G = cp.Variable((n, n))
    Ps = [cp.Variable((n, n), symmetric=True) for _ in verts]
    cons = [P >> np.eye(n) for P in Ps]
    for (A, B), P in zip(verts, Ps):
        for K in gains:
            Acl = A + B @ np.atleast_2d(K) @ C_OUT
            M = cp.bmat([[rho ** 2 * P - eps * np.eye(n), Acl.T @ G.T], [G @ Acl, G + G.T - P]])
            cons.append(0.5 * (M + M.T) >> 0)
    prob = cp.Problem(cp.Minimize(0), cons)
    try:
        prob.solve(solver=solver)
    except Exception:
        return False, None
    ok = prob.status in ("optimal", "optimal_inaccurate")
    return ok, ([P.value for P in Ps] if ok else None)


def best_rate_extended(verts, gains, lo=0.5, hi=0.9999, iters=16):
    ok, _ = robust_extended(verts, gains, rho=hi)
    if not ok:
        return np.nan
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if robust_extended(verts, gains, rho=mid)[0]:
            hi = mid
        else:
            lo = mid
    return hi
