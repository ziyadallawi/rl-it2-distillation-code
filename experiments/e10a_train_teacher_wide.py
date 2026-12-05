"""E10a: retrain the PPO teacher on the wide randomization ranges.

Identical to E01 (same PPO settings, network, reward, seed and step budget) except
that the training environment uses config.DR_WIDE and measurement noise x2, i.e. the
"wide" condition of E07. Outputs: models/teacher_wide/teacher_ppo_wide.zip,
checkpoints in models/teacher_wide/, and results/e10/e10a_train_log.csv.
"""
import os, sys, time, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments")); warnings.filterwarnings("ignore")

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
import config as C
from e01_train_teacher import PPO_CFG, N_ENVS

MODEL_DIR = os.path.join(ROOT, "models", "teacher_wide")


def make_env(rank):
    def _f():
        sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
        warnings.filterwarnings("ignore")
        import config as C
        from env_outer import OuterLoopQuadEnv
        env = Monitor(OuterLoopQuadEnv(randomize=True, noise=True, dr=C.DR_WIDE,
                                       noise_scale=C.NOISE_SCALE_WIDE))
        env.reset(seed=C.TRAIN_SEED * 100 + rank)
        return env
    return _f


class LogCB(BaseCallback):
    def __init__(self, path, every=50_000):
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
            self.model.save(os.path.join(MODEL_DIR, f"ckpt_{self.num_timesteps}"))
            self.next += self.every
        return True


def train(total=1_200_000, log_path="e10/e10a_train_log.csv"):
    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.set_num_threads(1)
    venv = SubprocVecEnv([make_env(i) for i in range(N_ENVS)])
    model = PPO("MlpPolicy", venv, seed=C.TRAIN_SEED, verbose=0, device="cpu", **PPO_CFG)
    model.learn(total_timesteps=total, callback=LogCB(log_path))
    model.save(os.path.join(MODEL_DIR, "teacher_ppo_wide"))
    venv.close()
    return os.path.join(MODEL_DIR, "teacher_ppo_wide")
