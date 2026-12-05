<!-- claude-science-folder-record: Claude Science rewrites this file after each cell until you edit it; keep your own notes in another file -->
# Claude Science log

What Claude ran in this folder and what those runs asked of Claude Science, oldest first, written by Claude Science from its records. `notebook.ipynb` beside this file holds the cells themselves with their outputs; the cell numbers here are the notebook's.
Environment prj-p-eegtnqjhrjh6-py: not built: Claude saw no package request succeed in this conversation; Python cells ran on the compute service's own Python.
Not recorded: which of your files a cell opened, and the conversation itself.
Not listed: a cell that was refused outright, such as one in a language that this machine does not have.

## Conversation 1 · 2026-12-04

```text
14:31  cell 1 · Python · 2 min 40 s — E06a: collect teacher-labelled DAgger dataset (120 episodes)
       wrote results/e06/e06_dataset.npz
14:32  cell 2 · Python · 21 s — Unit test of the alternating constrained fit on synthetic targets
14:35  cell 3 · Python · 1 min 31 s — E06b: stability-constrained consequent fits (IT2, T1; xy, z; 3 decay targets)
       wrote results/e06/e06b_fits.csv, results/e06/e06b_gains.npy
14:38  cell 4 · Python · 5 min 41 s — E06c: closed-loop evaluation of certified students (rho=0.999), 30 seeds x 2 conditions
       wrote results/e06/e06c_eval.csv, results/e06/e06c_fidelity.csv, results/e06/e06c_wilcoxon.csv
14:41  cell 5 · Python · 8.7 s — E06d timing check: two structure evaluations
14:47  cell 6 · Python · 15 min — E06d: NSGA-II structure search (pop 24, 12 generations, 2 workers)
       wrote results/e06/e06d_front.csv, results/e06/e06d_history.csv
14:48  cell 7 · Python · 2.2 s — Figures: closed-loop IAE per controller and integral gains before/after certification
       wrote results/e06/fig_e06_gains.png, results/e06/fig_e06_iae.png
14:48  cell 8 · Python · 0.4 s — Redraw IAE figure as paired ratio to the teacher (same seeds)
       wrote results/e06/fig_e06_iae.png
14:48  cell 9 · Python · 0.3 s — Fix label overlap in IAE ratio figure
       wrote results/e06/fig_e06_iae.png
14:52  cell 10 · Python · 0.4 s — Figure: fit error versus certified decay rate (E06b)
       wrote results/e06/fig_e06_tradeoff.png
14:52  cell 11 · Python · 0.2 s — Redraw trade-off figure: xy only, clean ticks and legend
       wrote results/e06/fig_e06_tradeoff.png
15:03  cell 12 · Python · 0.2 s — E06d analysis: IT2 vs type-1 in the search history, Pareto figure
       wrote results/e06/fig_e06_pareto.png
15:04  cell 13 · Python · 1 min 2 s — Paired check: each Pareto structure refitted as type-1 (r = 1)
       wrote results/e06/e06d_it2_vs_t1.csv
15:05  cell 14 · Python · 0.2 s — Redraw Pareto figure with paired type-1 refits of the front
       wrote results/e06/fig_e06_pareto.png
15:05  cell 15 · Python · 0.2 s — Pareto figure: make room for the legend
       wrote results/e06/fig_e06_pareto.png
15:19  cell 16 · Python · 5.2 s — E07a check: default environment unchanged (PID E00 metrics reproduce on 5 seeds)
15:20  cell 17 · Python · failed after 41 s — E07b: 5 distillation seeds + teacher/PID reference, 2 parallel workers
       PicklingError: Can't pickle <function job at 0x7f0a55a0b880>: attribute lookup job on __main__ failed
15:24  cell 18 · Python · 24 min — E07b: 5 distillation seeds + teacher/PID reference, 2 parallel workers (retry)
       wrote results/e07/e07_eval_reference.csv, results/e07/e07_eval_seed3.csv, results/e07/e07_eval_seed4.csv, results/e07/e07_eval_seed5.csv and 9 more
15:35  cell 19 · Python · 0.3 s — Peek at E07 fits for seeds finished so far
       (the kernel had been replaced before this cell: earlier variables were gone)
       wrote results/e07/e07_eval_seed1.csv, results/e07/e07_eval_seed2.csv, results/e07/e07_fits_seed1.csv, results/e07/e07_fits_seed2.csv and 4 more
15:51  cell 20 · Python · 12 s — E07c: IT2 vs T1 across 5 seeds (hierarchical bootstrap, Wilcoxon), fits, crash counts
       wrote results/e07/e07_comparisons.csv, results/e07/e07_fit_pairs.csv
15:52  cell 21 · Python · 2.1 s — E07c: crash episodes, wide-box LMI for PID, fit-level IT2/T1 counts
15:52  cell 22 · Python · 3.3 s — E07 figure: IT2-T1 differences per seed, and certified student versus references
       wrote results/e07/fig_e07_seeds.png
15:59  cell 23 · Python · 3.3 s — E08 feasibility: can any single gain be certified on the wide uncertainty box?
       (the kernel had been replaced before this cell: earlier variables were gone)
16:00  cell 24 · Python · 41 s — E08 smoke test: wide-box certified refit on a small dataset
16:01  cell 25 · Python · 8 min 44 s — E08: wide-box certified refit and closed-loop evaluation, 5 seeds on 2 workers
       wrote results/e08/e08_eval_seed1.csv, results/e08/e08_eval_seed2.csv, results/e08/e08_eval_seed3.csv, results/e08/e08_eval_seed4.csv and 16 more
16:10  cell 26 · Python · 13 s — E08 analysis: paired comparisons and crash counts
       wrote results/e08/e08_comparisons.csv, results/e08/e08_crashes.csv
16:12  cell 27 · Python · 13 min — E09: certification-box sweep (5 boxes) and closed loop, 5 seeds on 2 workers
       wrote results/e09/e09_eval_seed1.csv, results/e09/e09_eval_seed2.csv, results/e09/e09_eval_seed3.csv, results/e09/e09_eval_seed4.csv and 6 more
16:26  cell 28 · Python · 29 s — E09 analysis: IAE vs certification-box size, paired with PID, teacher and E07
       wrote results/e09/e09_comparisons.csv
16:27  cell 29 · Python · failed after 0.8 s — E09 figure: certification cost versus size of the certified uncertainty box
       KeyError: 'center right'
       wrote results/figures/5-1-ktq131.png
16:27  cell 30 · Python · 0.6 s — E09 figure: certification cost versus size of the certified uncertainty box (layout fixed)
       wrote results/e09/fig_e09_box_tradeoff.png
16:27  cell 31 · Python · 0.4 s — E09 figure: certification cost versus box size (direction cue moved into axis labels)
       wrote results/e09/fig_e09_box_tradeoff.png
16:30  cell 32 · Python · 43 min — E10a: train the PPO teacher on the wide randomization ranges (1.2M steps, 2 envs)
       wrote results/e10/e10a_train_log.csv
17:14  cell 33 · Python · 14 min — E10b: distil and certify students of the wide teacher, 5 seeds plus teacher reference
       wrote results/e10/e10_eval_seed1.csv, results/e10/e10_eval_seed2.csv, results/e10/e10_eval_seed3.csv, results/e10/e10_eval_seed4.csv and 22 more
17:28  cell 34 · Python · 18 s — E10 analysis: wide-teacher students against PID, both teachers and E07 students
       wrote results/e10/e10_comparisons.csv
19:03  cell 35 · Python · 1 min 43 s — E11 smoke test: build and certify each structure on a small dataset
       (the kernel had been replaced before this cell: earlier variables were gone)
19:05  cell 36 · Python · 16 min — E11: Pareto structures and one-rule controller, certified and flown, 5 seeds on 2 workers
       wrote results/e11/e11_eval_seed1.csv, results/e11/e11_eval_seed2.csv, results/e11/e11_eval_seed3.csv, results/e11/e11_eval_seed4.csv and 11 more
19:22  cell 37 · Python · 30 s — E11 analysis: IAE, final error and effort per structure, paired with PID, teacher and E07
       wrote results/e11/e11_comparisons.csv
19:22  cell 38 · Python · 11 s — E11: paired comparison of each fuzzy structure against the one-rule linear controller
       wrote results/e11/e11_vs_linear.csv
19:28  cell 39 · Python · 2 min 57 s — E12: LQR grid tuning on separate tuning episodes (45 candidates, 2 workers), then final evaluation
       wrote results/e12/e12_eval.csv, results/e12/e12_tuning.csv
19:31  cell 40 · Python · failed after 2.0 s — E12b: tune the LQR z axis separately (x-y fixed at the stage-1 best), then re-evaluate
       PicklingError: Can't pickle <function tune_z at 0x7fb2cffaa980>: attribute lookup tune_z on __main__ failed
19:32  cell 41 · Python · 3 min 52 s — E12b: tune the LQR z axis separately (x-y fixed at the stage-1 best), then re-evaluate
       wrote results/e12/e12_eval_z.csv, results/e12/e12_tuning_z.csv
19:36  cell 42 · Python · 26 s — E12 analysis: tuned certified LQR against PID, teacher and the distilled students (paired)
       (the kernel had been replaced before this cell: earlier variables were gone)
       wrote results/e12/e12_comparisons.csv
19:37  cell 43 · Python · 8 min 18 s — E12c: IAE-effort front of the LQR family on the evaluation episodes (45 x-y candidates, both conditions)
       wrote results/e12/e12_lqr_family_eval.csv, results/e12/e12_lqr_family_summary.csv
19:46  cell 44 · Python · 0.9 s — E12 figure: IAE versus control effort, LQR family against teacher, PID and distilled students
       wrote results/e12/e12_front_points.csv, results/e12/fig_e12_effort_front.png
19:46  cell 45 · Python · 0.4 s — E12 figure: IAE versus effort with all LQR candidates in view
       wrote results/e12/fig_e12_effort_front.png
19:49  cell 46 · Python · 57 s — E13 smoke test: teacher, PID, tuned LQR and one student on two tracking tasks, 5 episodes
19:50  cell 47 · Python · 1 h 1 min — E13: tracking test, 4 trajectories x 2 conditions x 36 controllers x 20 episodes on 2 workers
       wrote results/e13/
20:52  cell 48 · Python · 13 s — E13 analysis: tracking IAE, effort and position against the LQR front per trajectory and condition
       wrote results/e13/
— 2026-12-05 —
00:05  cell 49 · Python · 25 s — E14 smoke test: certified and simulated attraction region for two controllers
       (the kernel had been replaced before this cell: earlier variables were gone)
00:06  cell 50 · Python · 9.4 s — Diagnose where the saturated per-axis model fails to converge
00:07  cell 51 · Python · 17 s — E14 smoke test with both certificates and the long-horizon simulation
00:08  cell 52 · Python · 13 s — Diagnose the student's behaviour from the corners of the initial box
00:08  cell 53 · Python · 0.3 s — Inspect fuzzy widths and control along a diverging run
00:09  cell 54 · Python · 2 min 30 s — E14: check the weight fix, then certified and simulated attraction regions for all controllers
       wrote results/e14/e14_roa.csv
00:10  cell 55 · Python · 4.8 s — Check that the log-domain weights match the old ones and where the old ones collapsed
00:14  cell 56 · Python · 0.0 s — E14 summary: best certified scale per controller against the simulated scale
       wrote results/e14/e14_roa_best.csv, results/e14/e14_roa_summary.csv
00:22  cell 57 · Python · 50 s — E15 smoke test: two re-evaluation jobs and a paired check against E07
       wrote results/e15/parts/reg_1_IT2_certified_train_regulation.csv, results/e15/parts/track_1_IT2_9_rules_wide_eight-3.5s.csv
00:24  cell 58 · Python · 42 min — E15: re-evaluate all saved students with the corrected weights (210 jobs, 2 workers)
       wrote results/e15/parts/reg_1_E11_IT2_12_rules_train_regulation.csv, results/e15/parts/reg_1_E11_IT2_12_rules_wide_regulation.csv, results/e15/parts/reg_1_E11_IT2_16_rules_train_regulation.csv, results/e15/parts/reg_1_E11_IT2_16_rules_wide_regulation.csv and 204 more
01:07  cell 59 · Python · 11 s — E15: how much each student's results moved after the weight fix (same episodes)
       wrote results/e15/e15_eval.csv, results/e15/e15_old_vs_new.csv
01:07  cell 60 · Python · 36 s — E15: main paper comparisons recomputed from the corrected student runs
       wrote results/e15/e15_regulation_comparisons.csv, results/e15/e15_tracking_comparisons.csv
01:13  cell 61 · Python · 3.7 s — Extract antecedents and rule gains of the 9-rule students across five seeds
01:14  cell 62 · Python · 4.0 s — E16: linguistic rule table, mirror symmetry and effective-gain maps of the 9-rule students
       wrote results/e16/e16_effective_gains_xy.csv, results/e16/e16_rules_xy.csv, results/e16/e16_rules_xy_per_seed.csv, results/e16/fig_e16_rules_xy.png
01:17  cell 63 · Python · 2 min 31 s — E17 stage 1: collect z data and fit fixed-grid and linear z students under the LMI
       wrote results/e17/e17_fits.csv, results/e17/e17_fits_seed1.csv, results/e17/e17_fits_seed2.csv, results/e17/e17_fits_seed3.csv and 7 more
01:22  cell 64 · Python · 5 min 37 s — E17: refit with the extended scale grid, pick the scale, evaluate the new z students in closed loop
       wrote results/e17/e17_fits.csv, results/e17/e17_fits_seed1.csv, results/e17/e17_fits_seed2.csv, results/e17/e17_fits_seed3.csv and 27 more
01:29  cell 65 · Python · 38 s — E17 analysis: closed-loop comparisons, z rule table and certified attraction region of the new z students
       wrote results/e17/e17_comparisons.csv, results/e17/e17_eval.csv, results/e17/e17_roa_z.csv, results/e17/e17_rules_z.csv and 1 more
09:37  cell 66 · Python · 19 min — E18: tracking evaluation of the final controller and its linear-xy ablation (80 jobs)
       wrote results/e18/
09:56  cell 67 · Python · 18 s — E18 analysis: final controller against references and ablations, regulation and tracking
       wrote results/e18/
10:01  cell 68 · Python · 15 min — E19: distil and evaluate the Gevaert-style neuro-fuzzy baseline (5 seeds x 2 rule counts)
       wrote results/e19/e19_anfis_seed1_R4.pt, results/e19/e19_anfis_seed1_R9.pt, results/e19/e19_anfis_seed2_R4.pt, results/e19/e19_anfis_seed2_R9.pt and 26 more
10:18  cell 69 · Python · 9 min 53 s — E20: distil and evaluate the Araballi-style TSK baseline (5 seeds, 6 variants)
       wrote results/e20/e20_eval_seed1.csv, results/e20/e20_eval_seed2.csv, results/e20/e20_eval_seed3.csv, results/e20/e20_eval_seed4.csv and 11 more
10:18  cell 70 · Python · 10 s — E19 analysis: Gevaert-style baseline against the final controller, PID and the teacher
       wrote results/e19/e19_comparisons.csv, results/e19/e19_eval.csv, results/e19/e19_fits.csv
10:30  cell 71 · Python · 14 min — E21: distil and evaluate the VIPER-style decision-tree baseline (5 seeds x 3 depths)
       wrote results/e21/e21_eval_seed1_d8.csv, results/e21/e21_eval_seed2_d4.csv, results/e21/e21_eval_seed2_d6.csv, results/e21/e21_eval_seed2_d8.csv and 35 more
10:30  cell 72 · Python · 20 s — E20 analysis: Araballi-style TSK baseline against the final controller and PID
       wrote results/e20/e20_comparisons.csv, results/e20/e20_eval.csv, results/e20/e20_fits.csv
10:31  cell 73 · Python · failed after 2.8 s — Post-hoc stability check of the uncertified baselines (polytopic LMI and local linearisation)
       ModuleNotFoundError: No module named 'config'
       wrote results/e21/e21_fit_seed1_d4.csv, results/e21/e21_fit_seed1_d6.csv, results/e21/e21_tree_seed1_d4.pkl, results/e21/e21_tree_seed1_d6.pkl
10:32  cell 74 · Python · 17 s — Post-hoc stability check of the uncertified baselines (polytopic LMI and local linearisation)
       wrote results/e20/e20_e19_certificate_check.csv, results/e21/e21_eval_seed1_d4.csv, results/e21/e21_eval_seed1_d6.csv
10:45  cell 75 · Python · 13 s — E21 analysis: VIPER-style trees against the final controller and PID
       wrote results/e21/e21_comparisons.csv, results/e21/e21_eval.csv, results/e21/e21_fits.csv
10:57  cell 76 · Python · 3.4 s — Look up the missing DOIs and volume/pages on Crossref
10:57  cell 77 · Python · failed after 5.1 s — Look up the remaining reference and confirm three DOIs on Crossref
       HTTPError: HTTP Error 429: Too Many Requests
10:58  cell 78 · Python · 2.5 s — Paper figure: accuracy against effort for all controllers with the LQR front
       wrote results/paper_figs/fig_accuracy_effort.pdf, results/paper_figs/fig_accuracy_effort.png, results/paper_figs/fig_accuracy_effort_points.csv
10:59  cell 79 · Python · 6.4 s — Paper figure: paired IAE of every controller relative to the proposed one
       wrote results/paper_figs/fig_baselines_forest.csv, results/paper_figs/fig_baselines_forest.pdf, results/paper_figs/fig_baselines_forest.png
11:16  cell 80 · Python · 39 s — Certified attraction region of the final x-y students and IAE at matched effort on the LQR front
       wrote results/paper_figs/matched_effort.csv, results/paper_figs/roa_final_xy.csv
11:27  cell 81 · Python · 0.9 s — Cross-check headline numbers of abstract and conclusion against result CSVs
11:27  cell 82 · Python · 0.3 s — Check remaining headline numbers
```

<!--
These last lines are Claude Science's own, so that Vim and Neovim
take no words of this log for their settings.
-->
