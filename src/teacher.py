"""Deterministic wrapper around the trained PPO teacher."""
import numpy as np
from stable_baselines3 import PPO


class TeacherController:
    def __init__(self, path):
        self.model = PPO.load(path, device="cpu")

    def reset(self):
        pass

    def __call__(self, obs):
        a, _ = self.model.predict(np.asarray(obs, np.float32), deterministic=True)
        return np.clip(a, -1, 1)

    def batch(self, obs):
        a, _ = self.model.predict(np.asarray(obs, np.float32), deterministic=True)
        return np.clip(a, -1, 1)
