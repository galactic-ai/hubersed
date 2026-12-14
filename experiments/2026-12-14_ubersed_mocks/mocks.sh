#!/bin/bash
# Make UberSED training mocks (500k, uniform z, seed 1) and calibration mocks (384k, z from the
# baseline z_cal.npy, seed 2) with the C3K ER library, the DR1 resolution matrix bank and the saved
# SSP slots. The workers are forked from one FSPS setup. Noise is a later step.
# Run from the repository root on a node of your own, with PYTHONPATH on a C3K ER python-fsps build
# that has free_speclib and SPS_HOME on its data:
# BANK=<bank.npz> CACHE=<ssp_cache.npz> WORKERS=<n> bash experiments/2026-12-14_ubersed_mocks/mocks.sh
set -euo pipefail
: "${SPS_HOME:?set SPS_HOME}" "${BANK:?set BANK}" "${CACHE:?set CACHE}" "${WORKERS:?set WORKERS}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=.venv/bin/python
OUT=$SCRATCH/ubersed_mocks
mkdir -p "$OUT"
git log --oneline -1
echo "workers $WORKERS on $(hostname), start $(date)"
ARGS="--prior ubersed --bank $BANK --ssp-cache $CACHE --workers $WORKERS"
/usr/bin/time -v $PY scripts/make_model_seds.py -n 500000 --seed 1 $ARGS -o "$OUT/train_seds.h5"
/usr/bin/time -v $PY scripts/make_model_seds.py -n 384000 --seed 2 $ARGS \
    --z results/2026-12-13_desi_matched_mocks/z_cal.npy -o "$OUT/cal_seds.h5"
ls -la "$OUT"
echo "end $(date)"
