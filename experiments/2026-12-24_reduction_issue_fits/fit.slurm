#!/bin/bash
#SBATCH -J reduction_fits
#SBATCH -N 2
#SBATCH -n 2
#SBATCH -o results/2026-12-24_reduction_issue_fits/%x_%A_%a.out
# Run pocoMC and predict for one spectrum per array task, spread over its nodes. A resubmit resumes.
# Submit from the repository root with the C3K ER python-fsps build on PYTHONPATH, its data in SPS_HOME
# and its SSP cache in CACHE:
# sbatch -A <account> -p <partition> -t <time> --array=0-5 experiments/2026-12-24_reduction_issue_fits/fit.slurm
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
launch="" mpi=""
if [ "$SLURM_NNODES" -gt 1 ]; then launch=ibrun mpi=--mpi; fi
for action in run predict; do
    $launch taskset -c 0 .venv/bin/python experiments/2026-12-24_reduction_issue_fits/fit.py \
        "$action" --target "$SLURM_ARRAY_TASK_ID" --cache "$CACHE" $mpi
done
