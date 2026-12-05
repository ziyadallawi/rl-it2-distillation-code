"""E18: tracking with the final controller adopted by the author after E17.

Final controller: x-y = nine-rule IT2 student of E11, z = one-rule (linear)
certified student of E17. Ablation with the same z: x-y = one-rule (linear)
student of E11. Same trajectories, conditions and episodes as E13/E15; the
teacher, PID and LQR runs of E13 are the references. Regulation results of the
final controller are in E17 (results/e17, "xy 9 rules + z Linear 1 rule").
"""
import os, sys, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments")); warnings.filterwarnings("ignore")

import torch
from student import StudentController
from distill import A_SCALE
from e11_pareto_cl import linear_fis
import e13_tracking as E13
import e17_z_grid as Z

FINAL = "Final (xy 9 rules + z linear)"
ABL = "xy linear + z linear"


def controller(seed, name):
    z = Z.load_z(seed, "Linear 1 rule")
    if name == FINAL:
        xy = Z.xy_e11(seed)
    else:
        xy = linear_fis()
        xy.load_state_dict(torch.load(os.path.join("e11", f"e11_xy_students_seed{seed}.pt"))["Linear 1 rule"])
    return StudentController(xy, z, A_SCALE)


def job(spec, out_dir="e18/parts"):
    torch.set_num_threads(1)
    seed, name, cond, task = spec
    path = os.path.join(out_dir, f"{seed}_{'final' if name == FINAL else 'ablation'}_{cond}_{task}.csv")
    if os.path.exists(path):
        return path
    df = E13.evaluate_track(controller(seed, name), name, cond, task)
    df["task"] = task; df["dseed"] = seed
    df.to_csv(path + ".tmp", index=False); os.replace(path + ".tmp", path)
    return path


def all_specs():
    return [(s, n, c, t) for s in range(1, 6) for n in [FINAL, ABL] for c in ["train", "wide"] for t in E13.TASKS]
