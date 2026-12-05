"""Decision-tree baseline after VIPER (Bastani, Pu and Solar-Lezama, NeurIPS 2018).

What is kept: DAgger-style imitation into a decision tree, the tree retrained on the
aggregated data at each iteration, and the final policy chosen among the iterates by its
closed-loop performance (here mean IAE on five tuning episodes, seeds 3000-3004, training
condition; these seeds are also the LQR tuning seeds and are disjoint from evaluation).
What is adapted: VIPER weights each sample by the gap between the best and worst Q-values
of a discrete-action teacher. The teacher here is a PPO policy with a continuous action and
no Q-function, so the samples are not weighted, and regression trees (CART, squared error)
replace classification trees. The per-axis structure of this study is kept (inputs
[e_p, e_v, z], one tree shared by x and y, one for z), with the DAgger budget of the other
students (4 iterations x 20 episodes, beta = 0.5^it).
"""
import numpy as np
from sklearn.tree import DecisionTreeRegressor

from distill import rollout, axis_data, A_SCALE


class TreeController:
    def __init__(self, txy, tz):
        self.txy, self.tz = txy, tz

    def reset(self):
        pass

    def __call__(self, obs):
        Y = np.stack([obs[0:3], obs[3:6], obs[6:9]], axis=1)
        u = np.array([*self.txy.predict(Y[0:2]), self.tz.predict(Y[2:3])[0]])
        return np.clip(u / A_SCALE, -1, 1)


def viper(env, teacher, depth, score, iters=4, eps_per_iter=20, seed=0):
    """score(controller) -> lower is better (closed-loop IAE on tuning episodes)."""
    rng = np.random.default_rng(seed)
    O_all, Y_all, student, cands = [], [], None, []
    for it in range(iters):
        beta = 1.0 if it == 0 else 0.5 ** it
        actor = teacher if student is None else student
        for e in range(eps_per_iter):
            O, Y = rollout(env, actor, teacher, seed=seed * 100000 + 70000 + it * 1000 + e, beta_teacher=beta, rng=rng)
            O_all.append(O); Y_all.append(Y)
        (Yxy, Uxy), (Yz, Uz) = axis_data(np.concatenate(O_all), np.concatenate(Y_all))
        txy = DecisionTreeRegressor(max_depth=depth, random_state=seed).fit(Yxy, Uxy)
        tz = DecisionTreeRegressor(max_depth=depth, random_state=seed).fit(Yz, Uz)
        student = TreeController(txy, tz)
        cands.append(dict(iter=it, ctl=student, score=score(student),
                          mse_xy=float(np.mean((txy.predict(Yxy) - Uxy) ** 2)), mse_z=float(np.mean((tz.predict(Yz) - Uz) ** 2)),
                          leaves=txy.get_n_leaves() + tz.get_n_leaves()))
    best = min(cands, key=lambda c: c["score"])
    return best["ctl"], [{k: v for k, v in c.items() if k != "ctl"} for c in cands], best["iter"]
