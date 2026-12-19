#!/bin/bash
#SBATCH -J emline_ladder
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -o results/2026-11-07_emline_ladder_39627770174637084/%x_%A_%a.out
# Run pocoMC and predict for one ladder step per node. The array task is the step, and a resubmit resumes.
# Submit from the repository root with the python-fsps build of the step's library on PYTHONPATH, its
# data in SPS_HOME and its SSP cache in CACHE:
# sbatch -A <account> -p <partition> -t <time> --array=3-6 \
#     experiments/2026-11-07_emline_ladder_39627770174637084/fit.slurm
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for action in run predict; do
    taskset -c 0 .venv/bin/python experiments/2026-11-07_emline_ladder_39627770174637084/fit.py \
        "$action" --step "$SLURM_ARRAY_TASK_ID" --cache "$CACHE"
done
