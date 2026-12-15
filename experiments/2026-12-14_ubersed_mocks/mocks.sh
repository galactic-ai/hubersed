#!/bin/bash
# Make UberSED training mocks (SET=train: 500k, uniform z, seed 1) or calibration mocks (SET=cal:
# 384k, z from the baseline z_cal.npy, seed 2) with the C3K ER library, the DR1 resolution matrix
# bank and the saved SSP slots. The workers are forked from one FSPS setup. Noise is a later step.
# PRIOR=ubersed_pop draws the broad EWs from the population prior; OUT sets the output folder.
# Run from the repository root on a node of your own, with PYTHONPATH on a C3K ER python-fsps build
# that has free_speclib and SPS_HOME on its data:
# SET=<train|cal> BANK=<bank.npz> CACHE=<ssp_cache.npz> WORKERS=<n> \
#     bash experiments/2026-12-14_ubersed_mocks/mocks.sh
set -euo pipefail
: "${SPS_HOME:?set SPS_HOME}" "${BANK:?set BANK}" "${CACHE:?set CACHE}" "${WORKERS:?set WORKERS}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=.venv/bin/python
PRIOR=${PRIOR:-ubersed} OUT=${OUT:-$SCRATCH/ubersed_mocks}
mkdir -p "$OUT"
case ${SET:?set SET to train or cal} in
    train) SETARGS="-n 500000 --seed 1" ;;
    cal) SETARGS="-n 384000 --seed 2 --z results/2026-12-13_desi_matched_mocks/z_cal.npy" ;;
    *) echo "SET must be train or cal" >&2; exit 1 ;;
esac
git log --oneline -1
echo "$SET: workers $WORKERS on $(hostname), start $(date)"
/usr/bin/time -v $PY scripts/make_model_seds.py $SETARGS --prior "$PRIOR" --bank "$BANK" \
    --ssp-cache "$CACHE" --workers "$WORKERS" -o "$OUT/${SET}_seds.h5"
ls -la "$OUT/${SET}_seds.h5"
echo "end $(date)"
