#!/bin/bash
# Add sigma-flow noise to the UberSED mocks of mocks.sh with the baseline seeds and starts
# (SET=train: seed 1, start 0; SET=cal: seed 2, start 500,736, so no target_id repeats).
# Pixels where the mock's bank target has no data get flux 0 and weight 0. OUT is mocks.sh's OUT.
# Run from the repository root on a node of your own, after mocks.sh, with the bank mocks.sh used:
# SET=<train|cal> BANK=<bank.npz> WORKERS=<n> bash experiments/2026-12-14_ubersed_mocks/noise.sh
set -euo pipefail
: "${BANK:?set BANK}" "${WORKERS:?set WORKERS}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=.venv/bin/python
OUT=${OUT:-$SCRATCH/ubersed_mocks}
case ${SET:?set SET to train or cal} in
    train) SETARGS="--seed 1 --start 0" ;;
    cal) SETARGS="--seed 2 --start 500736" ;;
    *) echo "SET must be train or cal" >&2; exit 1 ;;
esac
git log --oneline -1
echo "$SET: workers $WORKERS on $(hostname), start $(date)"
/usr/bin/time -v $PY scripts/make_prospector_noisy_sed.py --input "$OUT/${SET}_seds.h5" \
    --outdir "$OUT/${SET}_noisy" --bank "$BANK" --workers "$WORKERS" $SETARGS
ls -la "$OUT/${SET}_noisy"
echo "end $(date)"
