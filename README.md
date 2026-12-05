# Stability-Certified Distillation of Deep Reinforcement Learning Quadrotor Policies into Interpretable Takagi-Sugeno-Kang Fuzzy Controllers

Code, trained models and result files for the paper of the same title by Ziyad T. Allawi (College of Artificial Intelligence, University of Baghdad), submitted to *Engineering Applications of Artificial Intelligence*.

A proximal policy optimization (PPO) policy for the position loop of a quadrotor is distilled into a Takagi-Sugeno-Kang (TSK) fuzzy controller. The rule gains are fitted under extended linear matrix inequality (LMI) conditions over a polytope of model uncertainty, so that the closed loop is certified stable, and a region of attraction is estimated under command saturation. Everything runs in simulation with gym-pybullet-drones (Crazyflie 2.x model, drag on, 240 Hz physics and attitude loop, 48 Hz position loop).

## Requirements

Python 3.13 and the packages in `requirements.txt`. gym-pybullet-drones (version 2.2.0) is installed from its repository. The convex problems are solved with CVXPY and Clarabel. The results were produced on 2 CPU cores; no GPU is needed.

## Layout

| Folder | Content |
|---|---|
| `config.py` | Every parameter of the plant, the uncertainty ranges, the reward and the seeds |
| `src/` | Environment (`env_outer.py`), onboard PID as commanded acceleration (`baselines.py`), PPO teacher (`teacher.py`), IT2/type-1 TSK student (`student.py`), DAgger (`distill.py`), per-axis model and LMI tests (`lmi.py`), certified fit (`stable_fit.py`), NSGA-II (`nsga2.py`), metrics (`evaluate.py`), and the re-implemented baselines (`anfis_gevaert.py`, `araballi_tsk.py`, `viper_tree.py`, each with a header listing what was taken from the original paper and what was adapted) |
| `experiments/` | One script per experiment, `e00` to `e21` |
| `models/` | PPO teacher (`teacher_ppo.zip`) with its training checkpoints, the teacher retrained on the wider ranges (`teacher_wide/`), and the first uncertified students (E03) |
| `results/` | Raw result files of every experiment (`results/eXX/`), including the distilled students (`*.pt`), and the files computed for the paper (`results/paper/`) |
| `figures/` | Figures of the paper and their data files |
| `notebooks/` | `analysis_cells.ipynb`: every computation cell that was run, in order, with its recorded output; `analysis_log.md`: the run log |

## How the experiments are run

- `e00` to `e05` are standalone scripts (`python experiments/e01_train_teacher.py`, etc.).
- From `e06` on, each script is a module whose functions (`job`, `run_seed`, `all_specs`, ...) were called from the analysis cells, usually one job per distillation seed in parallel. Run them with `results/` as the working directory, since their default input and output folders (`e07/`, `e11/`, ...) are relative to it. The exact calls, their order and their outputs are in `notebooks/analysis_cells.ipynb`. The cells there use the absolute paths of the machine on which they were run; replace them with the path of this folder.
- The analysis and figure cells of E09, E17, E18 and E19 to E21, and the two summary figures of the paper, are in the notebook. The figure cells load a plotting-style helper that is not part of this repository; without it they draw with the default matplotlib style.

Approximate times on 2 CPU cores: teacher training (E01) 41 min; E07 25 min; E13 62 min; E15 43 min; most other experiments 3 to 20 min.

## Where the numbers of the paper come from

| Paper item | Experiment | Result file |
|---|---|---|
| Cost of the certificate (about 6% in IAE) | E06, E07 | `results/e07/e07_comparisons.csv` |
| IT2 vs type-1, nine rules vs linear (regulation and tracking) | E15 | `results/e15/e15_regulation_comparisons.csv`, `results/e15/e15_tracking_comparisons.csv` |
| Rule table and effective-gain map | E16 | `results/e16/e16_rules_xy.csv`, `figures/fig_e16_rules_xy.png` |
| Vertical-axis student (grid vs linear) | E17 | `results/e17/e17_comparisons.csv`, `results/e17/e17_roa_z.csv` |
| Final controller vs PID, teacher and LQR; tracking | E17, E18 | `results/e18/e18_final_comparisons.csv` |
| Accuracy and effort front, matched effort | E12, paper | `figures/fig_accuracy_effort_points.csv`, `results/paper/matched_effort.csv` |
| Published distillation baselines and their stability check | E19, E20, E21 | `results/e19..e21/`, `results/e20/e20_e19_certificate_check.csv`, `figures/fig_baselines_forest.csv` |
| Certification box sweep | E09 | `results/e09/e09_comparisons.csv`, `figures/fig_e09_box_tradeoff.png` |
| Region of attraction under saturation | E14 | `results/e14/`, `results/paper/roa_final_xy.csv` |

Comparisons are paired on the same episodes; the 95% intervals come from a two-level bootstrap (distillation seeds, then episodes; 10,000 draws).

## Implementation note

The rule weights of the student are computed in the log domain (`STABLE_NORM = True` in `src/student.py`). The direct form, with a small constant in the denominator, returns zero weights far from all centers, which takes the controller out of the convex hull assumed by the certificate. Results from E14 on, and the re-evaluation in E15, use the log-domain form.

## Use of AI assistance

The simulation, training and analysis code was written and run with the assistance of an AI assistant (Claude, Anthropic) under the direction of the author, who specified every experiment and checked the code and the results.

## License and citation

The code is released under the MIT License (see `LICENSE`). The result files and trained models are provided under the same terms. If you use this repository, please cite the paper (reference to be added after publication).

Contact: Ziyad T. Allawi, ziyad.allawi@coeng.uobaghdad.edu.iq
