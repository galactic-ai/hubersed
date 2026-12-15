#!/bin/bash
# Pair the masked UberSED and DESI latents of encode.sh, fit the 20 outlier flows (four sets, seeds
# 0 to 4) on the three A100s of one node and score every row, as the 2026-12-13 baseline list.
# OUT sets the results folder, LATENTS the mock latents; DESI latents stay in the default folder.
# Run from the repository root on a GPU node of your own, after encode.sh:
# bash experiments/2026-12-14_ubersed_mocks/flows.sh 2>&1 | tee results/2026-12-14_ubersed_mocks/flows.log
set -euo pipefail
PY=.venv/bin/python
L=${LATENTS:-$SCRATCH/ubersed_mocks/latents_masked}
OUT=${OUT:-results/2026-12-14_ubersed_mocks}
MOCK="prospector_noise_spec_ubersed_{}latent_snr3.h5"
git log --oneline -1
echo "split $(date +%T)"
$PY scripts/outlier_flows.py $OUT split --train $L/train "$MOCK" --cal $L/cal "$MOCK" \
    --desi $SCRATCH/ubersed_mocks/latents_masked/desi "spender_spec_{}latent_snr3.h5"
for gpu in 0 1 2; do
    (
        j=0
        for seed in 0 1 2 3 4; do
            for set in cont15 15 cont10 10; do
                if [ $((j % 3)) = "$gpu" ]; then
                    CUDA_VISIBLE_DEVICES=$gpu $PY scripts/outlier_flows.py $OUT fit $set $seed \
                        > $OUT/fit_${set}_s${seed}.log 2>&1
                fi
                j=$((j + 1))
            done
        done
    ) &
done
wait
echo "flows $(ls $OUT/flow_*.pt | wc -l) of 20, score $(date +%T)"
$PY scripts/outlier_flows.py $OUT score
echo "end $(date +%T)"
