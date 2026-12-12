#!/bin/bash
#SBATCH -J baseline_sigma_mocks
#SBATCH -p development
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 128
#SBATCH -t 01:00:00
#SBATCH -o %x_%j.out
# Add sigma-flow noise to the baseline Cue mocks (mocks_cue_sigma_v1), then count the drops.
# Usage from the ls6 hubersed repo: sbatch -A <account> experiments/2026-12-11_baseline_sigma_mocks/run.slurm
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=.venv/bin/python
git log --oneline -1
$PY -c "import datasets, hubersed.mocks.noise"
# nproc follows OMP_NUM_THREADS, which TACC sets to 1; keep two cores for the writer and the pool
WORKERS=$(( SLURM_CPUS_ON_NODE - 2 ))
echo "workers $WORKERS on $(hostname)"
/usr/bin/time -v $PY scripts/make_prospector_noisy_sed.py \
    --input data/prospector_model/prospector_stochastic_model_seds_cue_500000.h5 \
    --outdir data/datasets/mocks_cue_sigma_v1 --workers "$WORKERS"
$PY experiments/2026-12-11_baseline_sigma_mocks/analysis.py
