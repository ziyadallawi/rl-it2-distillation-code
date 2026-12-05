"""E01: train the PPO teacher on the randomized regulation task.

Usage: python experiments/e01_train_teacher.py [total_steps]
Outputs: models/teacher_ppo.zip, models/ckpt_*.zip, results/e01_train_log.csv
"""
import os
import sys
import time
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
warnings.filterwarnings("ignore")

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

import config as C

PPO_CFG = dict(n_steps=2048, batch_size=256, n_epochs=10, learning_rate=3e-4,
               gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
               policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]),
                                  activation_fn=torch.nn.Tanh, log_std_init=-1.0))
N_ENVS = 2


def make_env(rank):
    def _f():
        sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
        warnings.filterwarnings("ignore")
        from env_outer import OuterLoopQuadEnv
        env = Monitor(OuterLoopQuadEnv(randomize=True, noise=True))
        env.reset(seed=C.TRAIN_SEED * 100 + rank)
        return env
    return _f


class LogCB(BaseCallback):
    def __init__(self, path, every=int(os.environ.get("LOG_EVERY", 50_000))):
        super().__init__()
        self.path, self.every, self.next = path, every, every
        self.t0 = time.time()
        with open(path, "w") as f:
            f.write("timesteps,wall_s,ep_rew_mean,ep_len_mean\n")

    def _on_step(self):
        if self.num_timesteps >= self.next:
            buf = self.model.ep_info_buffer
            r = np.mean([e["r"] for e in buf]) if buf else np.nan
            l = np.mean([e["l"] for e in buf]) if buf else np.nan
            with open(self.path, "a") as f:
                f.write(f"{self.num_timesteps},{time.time()-self.t0:.0f},{r:.2f},{l:.1f}\n")
            self.model.save(os.path.join(ROOT, "models", f"ckpt_{self.num_timesteps}"))
            self.next += self.every
        return True


if __name__ == "__main__":
    total = int(sys.argv[1]) if len(sys.argv) > 1 else 1_500_000
    torch.set_num_threads(1)
    venv = SubprocVecEnv([make_env(i) for i in range(N_ENVS)])
    model = PPO("MlpPolicy", venv, seed=C.TRAIN_SEED, verbose=0, device="cpu", **PPO_CFG)
    model.learn(total_timesteps=total, callback=LogCB(os.path.join(ROOT, "results", "e01_train_log.csv")))
    model.save(os.path.join(ROOT, "models", "teacher_ppo"))
    venv.close()
    print("done")
