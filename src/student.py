"""Interval type-2 TSK student controller with linear consequents (per axis).

For one axis, the controller input is y = [e_p, e_v, z]. The antecedents use
(e_p, e_v) only; the integral state z enters through the consequents.
Rule j (grid of M_p x M_v rules):
    IF e_p is A~_j1 AND e_v is A~_j2 THEN u_j = K_j y = k_p,j e_p + k_v,j e_v + k_i,j z
Each A~ is an IT2 Gaussian set with a fixed centre and an uncertain width
[s_lo, s_hi] (s_lo <= s_hi). Lower/upper firing strengths use the product t-norm.
Output processing (closed form, no Karnik-Mendel iterations):
    w_j = (alpha * f_lo_j + (1 - alpha) * f_hi_j) / sum_k (alpha * f_lo_k + (1 - alpha) * f_hi_k)
    u   = sum_j w_j K_j y
With alpha = 0.5 this is the Nie-Tan output. Because the weights are convex
and there is no bias term, u = K(y) y with K(y) in the convex hull of {K_j}:
this is the structure the LMI analysis in lmi.py needs. A type-1 student is
obtained by forcing s_lo = s_hi.
"""
import numpy as np
import torch
import torch.nn as nn

# True from E14 on: log-domain normalisation of the rule weights (see weights()).
STABLE_NORM = True


def _inv_softplus(x):
    return float(np.log(np.expm1(x)))


class IT2TSK(nn.Module):
    def __init__(self, centres_p, centres_v, width_p, width_v, type1=False, alpha=0.5,
                 learn_alpha=False):
        super().__init__()
        self.type1 = type1
        self.cp = nn.Parameter(torch.tensor(centres_p, dtype=torch.float64))
        self.cv = nn.Parameter(torch.tensor(centres_v, dtype=torch.float64))
        mp, mv = len(centres_p), len(centres_v)
        # widths: s_hi = softplus(raw), s_lo = s_hi * sigmoid(raw_ratio)  (so s_lo <= s_hi)
        self.raw_sp = nn.Parameter(torch.full((mp,), _inv_softplus(width_p), dtype=torch.float64))
        self.raw_sv = nn.Parameter(torch.full((mv,), _inv_softplus(width_v), dtype=torch.float64))
        r0 = 0.0 if not type1 else 50.0
        self.raw_rp = nn.Parameter(torch.full((mp,), r0, dtype=torch.float64), requires_grad=not type1)
        self.raw_rv = nn.Parameter(torch.full((mv,), r0, dtype=torch.float64), requires_grad=not type1)
        self.raw_alpha = nn.Parameter(torch.tensor(np.log(alpha / (1 - alpha)), dtype=torch.float64),
                                      requires_grad=learn_alpha)
        self.K = nn.Parameter(torch.zeros(mp * mv, 3, dtype=torch.float64))
        self.mp, self.mv = mp, mv

    # -------------------------------------------------------------- pieces
    def widths(self):
        sp_hi = nn.functional.softplus(self.raw_sp) + 1e-3
        sv_hi = nn.functional.softplus(self.raw_sv) + 1e-3
        if self.type1:
            return sp_hi, sp_hi, sv_hi, sv_hi
        sp_lo = sp_hi * torch.sigmoid(self.raw_rp)
        sv_lo = sv_hi * torch.sigmoid(self.raw_rv)
        return sp_lo, sp_hi, sv_lo, sv_hi

    def weights(self, y):
        ep, ev = y[:, 0:1], y[:, 1:2]
        sp_lo, sp_hi, sv_lo, sv_hi = self.widths()
        dp2 = (ep - self.cp) ** 2
        dv2 = (ev - self.cv) ** 2
        a = torch.sigmoid(self.raw_alpha)
        if not STABLE_NORM:                     # implementation used up to E13
            mp_lo, mp_hi = torch.exp(-dp2 / (2 * sp_lo ** 2)), torch.exp(-dp2 / (2 * sp_hi ** 2))
            mv_lo, mv_hi = torch.exp(-dv2 / (2 * sv_lo ** 2)), torch.exp(-dv2 / (2 * sv_hi ** 2))
            f_lo = (mp_lo[:, :, None] * mv_lo[:, None, :]).reshape(len(y), -1)
            f_hi = (mp_hi[:, :, None] * mv_hi[:, None, :]).reshape(len(y), -1)
            f = a * f_lo + (1 - a) * f_hi
            return f / (f.sum(dim=1, keepdim=True) + 1e-12)
        # E14 fix: same weights computed in the log domain. Far from all centres the
        # memberships underflow to 0 and the old form returned w = 0 (u = 0), which
        # leaves the convex hull assumed by the LMI. The softmax is always convex.
        lp_lo, lp_hi = -dp2 / (2 * sp_lo ** 2), -dp2 / (2 * sp_hi ** 2)
        lv_lo, lv_hi = -dv2 / (2 * sv_lo ** 2), -dv2 / (2 * sv_hi ** 2)
        l_lo = (lp_lo[:, :, None] + lv_lo[:, None, :]).reshape(len(y), -1)
        l_hi = (lp_hi[:, :, None] + lv_hi[:, None, :]).reshape(len(y), -1)
        lf = torch.logaddexp(torch.log(a) + l_lo, torch.log(1 - a) + l_hi)
        return torch.softmax(lf, dim=1)

    def forward(self, y):
        w = self.weights(y)                     # (N, R)
        u_rules = y @ self.K.T                  # (N, R)
        return (w * u_rules).sum(dim=1)

    # -------------------------------------------------------------- export
    def gains(self):
        return [k for k in self.K.detach().numpy()]

    def describe(self):
        sp_lo, sp_hi, sv_lo, sv_hi = [t.detach().numpy() for t in self.widths()]
        return dict(cp=self.cp.detach().numpy(), cv=self.cv.detach().numpy(),
                    sp=(sp_lo, sp_hi), sv=(sv_lo, sv_hi),
                    alpha=float(torch.sigmoid(self.raw_alpha)), K=self.K.detach().numpy())


class StudentController:
    """Wraps one IT2TSK for x and y (shared) and one for z; outputs normalized action."""

    def __init__(self, fis_xy, fis_z, a_scale):
        self.fis_xy, self.fis_z, self.a_scale = fis_xy, fis_z, np.asarray(a_scale)

    def reset(self):
        pass

    @torch.no_grad()
    def __call__(self, obs):
        ep, ev, z = obs[0:3], obs[3:6], obs[6:9]
        Y = torch.tensor(np.stack([ep, ev, z], axis=1), dtype=torch.float64)   # rows: x, y, z axis
        uxy = self.fis_xy(Y[0:2]).numpy()
        u = np.array([uxy[0], uxy[1], self.fis_z(Y[2:3]).numpy()[0]])
        return np.clip(u / self.a_scale, -1, 1)
