#!/bin/bash
# Fit the 20 flows of fit.py (four latent sets, seeds 0 to 4) on the three A100s of one node.
# SUPERSEDED: the code moved to hubersed.detect.outlier_flows (run it with scripts/outlier_flows.py); it is in the git history.
#SBATCH -J both_pairs_flows
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -o results/2026-12-13_both_pairs_outlier_list/fits_%A_%a.log

echo "Superseded: use scripts/outlier_flows.py."
exit 1
