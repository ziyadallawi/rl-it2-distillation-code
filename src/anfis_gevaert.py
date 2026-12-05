"""Neuro-fuzzy distillation baseline after Gevaert, Peck and Saeys (arXiv:2209.03357).

What is kept from the paper:
  * each rule has its own Gaussian set on every input (no grid), centre and width learned;
  * rule firing is a product t-norm with non-negative importance weights w_ij,
    each rule's weights divided by their maximum (so the most important input has weight 1);
  * normalised firing strengths, output = weighted sum of constant (zero-order) consequents;
  * initialisation by a Gaussian mixture model on [state, teacher output], one component
    per rule, diagonal covariance (input part -> centres and widths, output part -> consequent);
  * training on states visited by the student and labelled by the teacher;
  * an L1 penalty on the normalised importance weights (lambda_t = 0.5);
  * post-processing: antecedent terms with importance below 0.01 are pruned.
What is adapted, because the teacher here has a continuous action and not Q-values:
  * the loss is the mean squared error to the teacher action, not the KL divergence of
    softened Q-values; the output is clipped to the actuator limit as for the other students;
  * the per-axis structure of this study is kept (inputs [e_p, e_v, z], one model shared by
    x and y, one for z), and the data budget and DAgger schedule are those of the E07 students
    (4 iterations x 20 episodes, beta = 0.5^it, Adam, 400 epochs, lr 0.02 per iteration).
What is left out: the set-merging regulariser and the Jaccard merging step. They change the
readability of the sets, not the controller's output, so the closed loop is not affected.
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.mixture import GaussianMixture

import config as C
from distill import rollout, axis_data, A_SCALE


class GevaertFIS(nn.Module):
    def __init__(self, mu, sigma, c):
        super().__init__()
        R, n = mu.shape
        self.mu = nn.Parameter(torch.tensor(mu, dtype=torch.float64))
        self.raw_sigma = nn.Parameter(torch.tensor(np.log(np.expm1(np.maximum(sigma, 1e-2))), dtype=torch.float64))
        self.raw_w = nn.Parameter(torch.zeros(R, n, dtype=torch.float64))
        self.c = nn.Parameter(torch.tensor(c, dtype=torch.float64))
        self.register_buffer("mask", torch.ones(R, n, dtype=torch.float64))

    def tnorm_weights(self):
        w = nn.functional.softplus(self.raw_w) * self.mask
        return w / (w.max(dim=1, keepdim=True).values + 1e-12)

    def weights(self, y):
        sigma = nn.functional.softplus(self.raw_sigma) + 1e-3
        lm = -(y[:, None, :] - self.mu[None]) ** 2 / (2 * sigma[None] ** 2)      # log memberships (N, R, n)
        lf = (self.tnorm_weights()[None] * lm).sum(-1)                           # weighted product t-norm
        return torch.softmax(lf, dim=1)                                          # stable normalisation

    def forward(self, y):
        return self.weights(y) @ self.c

    def prune(self, thr=0.01):
        with torch.no_grad():
            self.mask *= (self.tnorm_weights() >= thr).double()


def gmm_init(Y, U, R, seed):
    X = np.column_stack([Y, U])
    g = GaussianMixture(R, covariance_type="diag", random_state=seed, reg_covar=1e-4).fit(X)
    return g.means_[:, :3], np.sqrt(g.covariances_[:, :3]), g.means_[:, 3]


def fit(fis, Y, U, umax, epochs=400, lr=0.02, lam_t=0.5, seed=0):
    torch.manual_seed(seed)
    Yt = torch.tensor(Y, dtype=torch.float64); Ut = torch.tensor(U, dtype=torch.float64)
    opt = torch.optim.Adam(fis.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        u = torch.clamp(fis(Yt), -umax, umax)
        loss = torch.mean((u - Ut) ** 2) + lam_t * fis.tnorm_weights().mean()
        loss.backward(); opt.step()
    with torch.no_grad():
        return float(torch.mean((torch.clamp(fis(Yt), -umax, umax) - Ut) ** 2))


class GevaertController:
    def __init__(self, fxy, fz):
        self.fxy, self.fz = fxy, fz

    def reset(self):
        pass

    @torch.no_grad()
    def __call__(self, obs):
        Y = torch.tensor(np.stack([obs[0:3], obs[3:6], obs[6:9]], axis=1), dtype=torch.float64)
        u = np.array([*self.fxy(Y[0:2]).numpy(), self.fz(Y[2:3]).numpy()[0]])
        return np.clip(u / A_SCALE, -1, 1)


def dagger(env, teacher, R, iters=4, eps_per_iter=20, seed=0):
    rng = np.random.default_rng(seed)
    O_all, Y_all, student, hist = [], [], None, []
    fxy = fz = None
    for it in range(iters):
        beta = 1.0 if it == 0 else 0.5 ** it
        actor = teacher if student is None else student
        for e in range(eps_per_iter):
            O, Y = rollout(env, actor, teacher, seed=seed * 100000 + it * 1000 + e, beta_teacher=beta, rng=rng)
            O_all.append(O); Y_all.append(Y)
        (Yxy, Uxy), (Yz, Uz) = axis_data(np.concatenate(O_all), np.concatenate(Y_all))
        if fxy is None:
            fxy = GevaertFIS(*gmm_init(Yxy, Uxy, R, seed)); fz = GevaertFIS(*gmm_init(Yz, Uz, R, seed))
        mxy = fit(fxy, Yxy, Uxy, C.A_MAX_XY, seed=seed + it); mz = fit(fz, Yz, Uz, C.A_MAX_Z, seed=seed + it)
        student = GevaertController(fxy, fz)
        hist.append(dict(iter=it, n=len(Yz), mse_xy=mxy, mse_z=mz))
    fxy.prune(); fz.prune()
    return student, hist
