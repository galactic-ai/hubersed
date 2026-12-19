#!/bin/bash
#SBATCH -J psb_sfh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -o results/2026-11-14_poco_psb_sfh/%x_%A_%a.out
# Run pocoMC and predict for one SFH model per node. Array task 0 is stochastic and 1 psb, and a resubmit
# resumes. Submit from the repository root with the C3K ER python-fsps build on PYTHONPATH, its data in
# SPS_HOME and its SSP cache in CACHE:
# sbatch -A <account> -p <partition> -t <time> --array=0-1 \
#     experiments/2026-11-14_poco_psb_sfh/fit.slurm
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
MODELS=(stochastic psb)
for action in run predict; do
    taskset -c 0 .venv/bin/python experiments/2026-11-14_poco_psb_sfh/fit.py \
        "$action" --model "${MODELS[$SLURM_ARRAY_TASK_ID]}" --cache "$CACHE"
done
