#!/bin/bash
# Pair the latents of encode.sh, fit the 20 baseline outlier flows (four sets, seeds 0 to 4) on the
# three A100s of one node, one flow per GPU, and score every row. The results folder keeps its name.
# Run from the repository root on a GPU node of your own, after encode.sh:
# bash experiments/2026-12-13_desi_matched_mocks/flows.sh
set -euo pipefail
PY=${PY:-.venv/bin/python}
L=data/latents
OUT=${OUT:-results/2026-12-13_both_pairs_outlier_list}
MOCK="prospector_noise_spec_miles_cue_{}latent_snr3.h5"
mkdir -p "$OUT"
git log --oneline -1
$PY scripts/outlier_flows.py $OUT split --train $L/mocks_miles_cue_train "$MOCK" \
    --cal $L/mocks_miles_cue_cal "$MOCK" --desi $L/desi_sv3_bright_v1 "spender_spec_{}latent_snr3.h5"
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
$PY scripts/outlier_flows.py $OUT score
