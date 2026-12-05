"""Compact NSGA-II (Deb et al., 2002) for box-bounded mixed-integer problems.

Variables are real in [lo, hi]; those listed in `int_idx` are rounded before
evaluation. Simulated binary crossover (eta_c) and polynomial mutation (eta_m),
binary tournament on (rank, crowding distance). Minimizes all objectives.
"""
import numpy as np


def nondominated_sort(F):
    n = len(F)
    S = [[] for _ in range(n)]
    cnt = np.zeros(n, int)
    fronts = [[]]
    for p in range(n):
        for q in range(n):
            if np.all(F[p] <= F[q]) and np.any(F[p] < F[q]):
                S[p].append(q)
            elif np.all(F[q] <= F[p]) and np.any(F[q] < F[p]):
                cnt[p] += 1
        if cnt[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[p]:
                cnt[q] -= 1
                if cnt[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    rank = np.empty(n, int)
    for i, f in enumerate(fronts[:-1]):
        rank[f] = i
    return fronts[:-1], rank


def crowding(F, idx):
    d = np.zeros(len(idx))
    if len(idx) <= 2:
        return np.full(len(idx), np.inf)
    sub = F[idx]
    for m in range(F.shape[1]):
        o = np.argsort(sub[:, m])
        d[o[0]] = d[o[-1]] = np.inf
        span = sub[o[-1], m] - sub[o[0], m]
        if span > 0:
            d[o[1:-1]] += (sub[o[2:], m] - sub[o[:-2], m]) / span
    return d


def _sbx(a, b, lo, hi, eta, rng):
    c1, c2 = a.copy(), b.copy()
    for i in range(len(a)):
        if rng.random() < 0.5 and abs(a[i] - b[i]) > 1e-12:
            u = rng.random()
            beta = (2 * u) ** (1 / (eta + 1)) if u <= 0.5 else (1 / (2 * (1 - u))) ** (1 / (eta + 1))
            c1[i] = 0.5 * ((1 + beta) * a[i] + (1 - beta) * b[i])
            c2[i] = 0.5 * ((1 - beta) * a[i] + (1 + beta) * b[i])
    return np.clip(c1, lo, hi), np.clip(c2, lo, hi)


def _pm(x, lo, hi, eta, pm, rng):
    y = x.copy()
    for i in range(len(x)):
        if rng.random() < pm:
            u = rng.random()
            d = (2 * u) ** (1 / (eta + 1)) - 1 if u < 0.5 else 1 - (2 * (1 - u)) ** (1 / (eta + 1))
            y[i] = x[i] + d * (hi[i] - lo[i])
    return np.clip(y, lo, hi)


def nsga2(evaluate, lo, hi, int_idx=(), pop=20, gens=10, eta_c=15, eta_m=20, seed=0,
          evaluate_batch=None, log=None):
    """evaluate(x) -> objective vector; or evaluate_batch(list of x) -> array (parallel).
    Returns (X, F, history) of the final population and all evaluations."""
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    nv = len(lo)

    def fix(x):
        x = x.copy()
        for i in int_idx:
            x[i] = np.round(x[i])
        return x

    def ev(Xs):
        Xs = [fix(x) for x in Xs]
        F = evaluate_batch(Xs) if evaluate_batch else np.array([evaluate(x) for x in Xs])
        return np.array(Xs), np.asarray(F, float)

    X, F = ev([lo + rng.random(nv) * (hi - lo) for _ in range(pop)])
    hist = [(0, x, f) for x, f in zip(X, F)]
    for gen in range(1, gens + 1):
        fronts, rank = nondominated_sort(F)
        cd = np.zeros(len(X))
        for f in fronts:
            cd[f] = crowding(F, f)

        def tour():
            i, j = rng.integers(len(X), size=2)
            return i if (rank[i], -cd[i]) < (rank[j], -cd[j]) else j
        kids = []
        while len(kids) < pop:
            a, b = X[tour()], X[tour()]
            c1, c2 = _sbx(a, b, lo, hi, eta_c, rng)
            kids += [_pm(c1, lo, hi, eta_m, 1 / nv, rng), _pm(c2, lo, hi, eta_m, 1 / nv, rng)]
        Xk, Fk = ev(kids[:pop])
        hist += [(gen, x, f) for x, f in zip(Xk, Fk)]
        XA, FA = np.vstack([X, Xk]), np.vstack([F, Fk])
        fronts, _ = nondominated_sort(FA)
        keep = []
        for f in fronts:
            if len(keep) + len(f) <= pop:
                keep += list(f)
            else:
                d = crowding(FA, f)
                keep += [f[i] for i in np.argsort(-d)[:pop - len(keep)]]
                break
        X, F = XA[keep], FA[keep]
        if log:
            log(f"gen {gen}: front size {len(nondominated_sort(F)[0][0])}, best mse {F[:, 0].min():.5f}")
    return X, F, hist
