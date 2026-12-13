#!/usr/bin/env bash
# Reproduces every new table/figure of the revision (about 45 min on 2 CPU cores).
# Marker files A_2.csv ... D_2.csv are read from the repository root; bimodality_in_polygon_metrics.csv from analysis/data.
# (set BD_REPO=/path/to/folder to read the marker files elsewhere).
set -e
cd "$(dirname "$0")"; mkdir -p results/figures
python3 validate_image_level.py      # S1: NumPy network vs Keras results of the first version (same folds)
python3 exp_main.py                  # primary protocol: 100 runs x 5 patient-grouped folds = 500 models per task
python3 summarize_main.py            # Table 6, Table 7, Fig. 12, Table 8 (thresholds), permutation importance, bootstrap CIs
python3 calib.py                     # calibration (Fig. 13c), ECE/Brier, cross-fitted recalibration
python3 exp_compare.py               # Table 9 (comparators, imbalance), Table 10 (marker subsets), M1 replacements, ROI size
python3 summarize_compare.py
python3 exp_nested.py                # nested cross-validation of hidden units x epochs
python3 stats_markers.py             # Fig. 2 tables (GEE + Holm, Cliff's delta), AUCs of bimodality statistics, ROI confounding
python3 hbm_synth.py                 # Fig. 7a, Supplementary S3
python3 sims_misc.py                 # Table 3 re-run, entropy bias (S4), Table 12 timings
python3 figs.py                      # Figs. 7, 11, 12, 13
python3 fig_inbreast.py              # Fig. 14
