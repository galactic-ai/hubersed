#!/bin/bash
# reject.py on one skx-dev node: why step 5 rejects some prior draws. SSP build, speclib free and
# pool as fit.py check; 1024 draws through step 5 predict with the exception kept.
# SUPERSEDED: ladder step 5 is retired with the split line widths; the code is in the git history.
# Submit from the repository root:
#   sbatch experiments/2026-11-07_emline_ladder_39627770174637084/reject.slurm
#SBATCH -J step5reject
#SBATCH -p skx-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:00:00
#SBATCH -A TG-PHY240056
#SBATCH -o /scratch/11006/nikhilgaruda/logs/step5reject_%j.log

echo "Superseded: ladder step 5 is retired."
exit 1
