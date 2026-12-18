#!/bin/bash
#SBATCH -J unflagged_map
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -o results/2026-12-18_unflagged_map_fits/%x_%j.out
# Prepare and fit the targets of targets_<NAME>.tsv on one node. A resubmit fits the missing starts.
# Submit from the repository root, with PYTHONPATH on a C3K ER python-fsps build that has
# free_speclib, SPS_HOME on its data, CACHE on its SSP cache and COADDS on the DR1 coadds:
# sbatch -A <account> -p <partition> -t <time> --export=ALL,NAME=<name>,WORKERS=<n> \
#     experiments/2026-12-18_unflagged_map_fits/fits.slurm
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${SPS_HOME:?set SPS_HOME}" "${CACHE:?set CACHE}" "${COADDS:?set COADDS}" "${NAME:?set NAME}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
FIT="/usr/bin/time -v .venv/bin/python experiments/2026-12-18_unflagged_map_fits/fit.py"
git log --oneline -1
echo "$NAME: workers $WORKERS on $(hostname), start $(date)"
[ -f "results/2026-12-18_unflagged_map_fits/$NAME/inputs.npz" ] || $FIT prep "$NAME" --coadds "$COADDS"
$FIT run "$NAME" --cache "$CACHE" --workers "$WORKERS"
echo "end $(date)"
