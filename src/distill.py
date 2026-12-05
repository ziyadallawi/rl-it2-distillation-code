"""DAgger distillation of the PPO teacher into per-axis TSK students (IT2 or T1)."""
import numpy as np
import torch

import config as C
from student import IT2TSK, StudentController

A_SCALE = np.array([C.A_MAX_XY, C.A_MAX_XY, C.A_MAX_Z])
GRID = dict(cp=[-1.0, 0.0, 1.0], cv=[-1.0, 0.0, 1.0], wp=0.5, wv=0.5)


def rollout(env, actor, labeller, seed, beta_teacher, rng):
    """One episode. The executed action is the teacher's with prob. beta, else the student's.
    Every visited observation is labelled by the teacher."""
    obs, _ = env.reset(seed=seed)
    actor.reset()
    O, Y = [], []
    while True:
        a_t = labeller(obs)
        a = a_t if rng.random() < beta_teacher else actor(obs)
        O.append(obs); Y.append(a_t)
        obs, r, term, trunc, info = env.step(a)
        if term or trunc:
            break
    return np.array(O), np.array(Y)


def axis_data(O, Y):
    """Split 9-dim obs / 3-dim teacher actions into per-axis samples (y, u[m/s^2])."""
    Yxy = np.concatenate([np.stack([O[:, i], O[:, 3 + i], O[:, 6 + i]], 1) for i in (0, 1)])
    Uxy = np.concatenate([Y[:, i] * A_SCALE[i] for i in (0, 1)])
    Yz = np.stack([O[:, 2], O[:, 5], O[:, 8]], 1)
    Uz = Y[:, 2] * A_SCALE[2]
    return (Yxy, Uxy), (Yz, Uz)


def new_fis(type1, K0=None):
    f = IT2TSK(GRID["cp"], GRID["cv"], GRID["wp"], GRID["wv"], type1=type1)
    if K0 is not None:
        with torch.no_grad():
            f.K[:] = torch.tensor(np.tile(K0, (f.K.shape[0], 1)))
    return f


def ls_gain(Yax, Uax, umax):
    m = np.abs(Uax) < 0.95 * umax            # fit the linear part on unsaturated samples
    K, *_ = np.linalg.lstsq(Yax[m], Uax[m], rcond=None)
    return K


def fit(fis, Yax, Uax, umax, epochs=400, lr=0.02, seed=0):
    torch.manual_seed(seed)
    Yt = torch.tensor(Yax, dtype=torch.float64); Ut = torch.tensor(Uax, dtype=torch.float64)
    opt = torch.optim.Adam([p for p in fis.parameters() if p.requires_grad], lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        u = torch.clamp(fis(Yt), -umax, umax)
        loss = torch.mean((u - Ut) ** 2)
        loss.backward()
        opt.step()
    with torch.no_grad():
        u = torch.clamp(fis(Yt), -umax, umax)
        return float(torch.mean((u - Ut) ** 2))


def dagger(env, teacher, type1, iters=6, eps_per_iter=30, seed=0, log=print):
    rng = np.random.default_rng(seed)
    data_O, data_Y = [], []
    fis_xy = fis_z = None
    student = None
    hist = []
    for it in range(iters):
        beta = 1.0 if it == 0 else 0.5 ** it
        actor = teacher if student is None else student
        for e in range(eps_per_iter):
            O, Y = rollout(env, actor, teacher, seed=seed * 100000 + it * 1000 + e,
                           beta_teacher=beta, rng=rng)
            data_O.append(O); data_Y.append(Y)
        O = np.concatenate(data_O); Y = np.concatenate(data_Y)
        (Yxy, Uxy), (Yz, Uz) = axis_data(O, Y)
        if fis_xy is None:
            fis_xy = new_fis(type1, ls_gain(Yxy, Uxy, C.A_MAX_XY))
            fis_z = new_fis(type1, ls_gain(Yz, Uz, C.A_MAX_Z))
        mse_xy = fit(fis_xy, Yxy, Uxy, C.A_MAX_XY, seed=seed + it)
        mse_z = fit(fis_z, Yz, Uz, C.A_MAX_Z, seed=seed + it)
        student = StudentController(fis_xy, fis_z, A_SCALE)
        hist.append(dict(iter=it, beta=beta, n_samples=len(O), mse_xy=mse_xy, mse_z=mse_z))
        log(hist[-1])
    return student, hist
