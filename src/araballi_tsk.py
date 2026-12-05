"""TSK distillation baseline after Araballi, Khan and Mohan (AAAI Symposium Series 2026; arXiv:2603.13257).

What is kept from the paper (method section of the arXiv HTML version):
  * K-Means (scikit-learn defaults) partitions the state space into N clusters, one rule each;
    N in {4, 8, 16};
  * per cluster and dimension a Gaussian set exp(-(s - c)^2 / (2 sigma^2)) or a triangular set
    with peak c and support [c - 1.5 sigma, c + 1.5 sigma];
  * product t-norm, normalised weighted average of the rule outputs;
  * affine consequents f_i(s) = w_i' s + b_i fitted by weighted ridge regression, sample weights
    alpha_i(s), penalty 0.1 ||w_i||^2, bias not penalised;
  * plain imitation from teacher rollouts (no DAgger).
What the paper leaves open, and the choice made here:
  * sigma is "the per-cluster spread": taken as the standard deviation of the cluster's samples
    in each dimension (floored at 1e-3);
  * the paper fits a scalar action; here one model per axis, as for every student in this study
    (inputs [e_p, e_v, z], one model shared by x and y, one for z);
  * a triangular model can give zero firing for every rule; then the rule of the nearest centre
    is used, so the output stays defined;
  * the data budget is 80 teacher episodes, the same number of episodes as the DAgger budget of
    the other students (4 x 20).
"""
import numpy as np
from sklearn.cluster import KMeans

import config as C
from distill import rollout, axis_data, A_SCALE


class AraballiTSK:
    def __init__(self, N, mf="gauss", lam=0.1, beta=1.5, seed=0):
        self.N, self.mf, self.lam, self.beta, self.seed = N, mf, lam, beta, seed

    def firing(self, Y):
        d = Y[:, None, :] - self.c[None]
        if self.mf == "gauss":
            a = np.exp(-(d ** 2) / (2 * self.s[None] ** 2)).prod(-1)
        else:
            a = np.clip(1 - np.abs(d) / (self.beta * self.s[None]), 0, None).prod(-1)
        z = a.sum(1) == 0
        if z.any():                                    # outside every support: nearest centre
            near = np.argmin(((Y[z, None, :] - self.c[None]) ** 2).sum(-1), 1)
            a[z] = 0; a[np.where(z)[0], near] = 1
        return a

    def fit(self, Y, U):
        km = KMeans(self.N, random_state=self.seed, n_init="auto").fit(Y)
        self.c = km.cluster_centers_
        self.s = np.array([np.maximum(Y[km.labels_ == i].std(0), 1e-3) if (km.labels_ == i).sum() > 1
                           else np.full(Y.shape[1], 1e-3) for i in range(self.N)])
        A = self.firing(Y)
        X = np.column_stack([Y, np.ones(len(Y))])
        P = np.diag([self.lam] * Y.shape[1] + [0.0])
        self.W = np.zeros((self.N, Y.shape[1] + 1))
        for i in range(self.N):
            Xw = X * A[:, i:i + 1]
            self.W[i] = np.linalg.solve(X.T @ Xw + P + 1e-9 * np.eye(X.shape[1]), Xw.T @ U)
        return self

    def __call__(self, Y):
        A = self.firing(Y)
        A = A / A.sum(1, keepdims=True)
        return (A * (np.column_stack([Y, np.ones(len(Y))]) @ self.W.T)).sum(1)

    # interpretability metrics of the paper
    def frad(self, Y):
        A = self.firing(Y); A = A / A.sum(1, keepdims=True)
        return float((A ** 2).sum(1).mean())

    def asg(self):
        return float(np.var(self.W[:, -1]))


class AraballiController:
    def __init__(self, mxy, mz):
        self.mxy, self.mz = mxy, mz

    def reset(self):
        pass

    def __call__(self, obs):
        Y = np.stack([obs[0:3], obs[3:6], obs[6:9]], axis=1)
        u = np.array([*self.mxy(Y[0:2]), self.mz(Y[2:3])[0]])
        return np.clip(u / A_SCALE, -1, 1)


def teacher_data(env, teacher, episodes=80, seed=0):
    rng = np.random.default_rng(seed)
    O, Yl = [], []
    for e in range(episodes):
        o, y = rollout(env, teacher, teacher, seed=seed * 100000 + 50000 + e, beta_teacher=1.0, rng=rng)
        O.append(o); Yl.append(y)
    return axis_data(np.concatenate(O), np.concatenate(Yl))
