"""E06a: teacher-labelled dataset for the stability-constrained fits.

Rollouts (randomized + noise): 40 with the teacher acting, 40 with the E03 IT2
student acting half of the time, 40 with the E03 IT2 student acting always.
Every visited observation is labelled with the teacher's action (DAgger).
Seeds are disjoint from the evaluation seeds (1000-1029).
Output (to OUT_DIR): e06_dataset.npz with O (N, 9), Y (N, 3), source (N,)
"""
import os, sys, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments")); warnings.filterwarnings("ignore")

import numpy as np
import torch
from env_outer import OuterLoopQuadEnv
from teacher import TeacherController
from distill import rollout
from e04_evaluate import load_student


def collect(out_dir):
    torch.set_num_threads(1)
    teacher = TeacherController(os.path.join(ROOT, "models", "teacher_ppo"))
    student = load_student("it2")
    env = OuterLoopQuadEnv(randomize=True, noise=True)
    rng = np.random.default_rng(6)
    O, Y, S = [], [], []
    for src, beta in enumerate([1.0, 0.5, 0.0]):
        for e in range(40):
            o, y = rollout(env, student, teacher, seed=600000 + src * 1000 + e,
                           beta_teacher=beta, rng=rng)
            O.append(o); Y.append(y); S.append(np.full(len(o), src))
    env.close()
    O, Y, S = np.concatenate(O), np.concatenate(Y), np.concatenate(S)
    np.savez(os.path.join(out_dir, "e06_dataset.npz"), O=O, Y=Y, source=S)
    return O, Y, S
