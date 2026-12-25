#!/bin/bash
#SBATCH -J continuum_ladder
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -o results/2026-11-01_poco_repeats/%x_%A_%a.out
# Run pocoMC and predict for one ladder step per node. The array task is the step, and a resubmit resumes.
# Submit from the repository root with the python-fsps build of the step's library on PYTHONPATH, its
# data in SPS_HOME and its SSP cache in CACHE:
# sbatch -A <account> -p <partition> -t <time> --array=2-4 \
#     experiments/2026-11-01_poco_repeats/fit.slurm
# Add -N 2 -n 2 to spread one fit over two nodes.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
launch="" mpi=""
if [ "$SLURM_NNODES" -gt 1 ]; then launch=ibrun mpi=--mpi; fi
for action in run predict; do
    $launch taskset -c 0 .venv/bin/python experiments/2026-11-01_poco_repeats/fit.py \
        "$action" --step "$SLURM_ARRAY_TASK_ID" --cache "$CACHE" $mpi
done
