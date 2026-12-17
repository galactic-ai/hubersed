#!/bin/bash
# Fit the 20 outlier flows (four sets, seeds 0 to 4) on the latents of encode_current.sh (ENC=current)
# or encode_cue.sh (ENC=cue) for one mock set, on the three A100s of one node, and score every row,
# as 2026-12-14_ubersed_mocks/flows.sh. Results go to results/2026-12-16_train_cue_mask_spender/<ENC>_<MOCKS>.
# A rerun keeps latents.npz and the flows already saved, and fits only the missing ones.
# Run from the repository root on a GPU node of your own, after the encode of all three sets:
# ENC=<current|cue> MOCKS=<ubersed|pop> bash experiments/2026-12-16_train_cue_mask_spender/flows.sh
set -euo pipefail
PY=.venv/bin/python
L=$SCRATCH/cue_mask_spender/latents_${ENC:?set ENC to current or cue}
OUT=results/2026-12-16_train_cue_mask_spender/${ENC}_${MOCKS:?set MOCKS to ubersed or pop}
MOCK="prospector_noise_spec_ubersed_{}latent_snr3.h5"
git log --oneline -1
if [ ! -f $OUT/latents.npz ]; then
    echo "split $(date +%T)"
    $PY scripts/outlier_flows.py $OUT split --train $L/$MOCKS/train "$MOCK" --cal $L/$MOCKS/cal "$MOCK" \
        --desi $L/desi "spender_spec_{}latent_snr3.h5"
fi
todo=()
for seed in 0 1 2 3 4; do
    for set in cont15 15 cont10 10; do
        [ -f $OUT/flow_${set}_s${seed}.pt ] || todo+=("$set $seed")
    done
done
echo "fits to run ${#todo[@]} $(date +%T)"
for gpu in 0 1 2; do
    (
        for ((j = gpu; j < ${#todo[@]}; j += 3)); do
            read -r set seed <<< "${todo[j]}"
            CUDA_VISIBLE_DEVICES=$gpu $PY scripts/outlier_flows.py $OUT fit $set $seed \
                > $OUT/fit_${set}_s${seed}.log 2>&1
        done
    ) &
done
wait
echo "flows $(ls $OUT/flow_*.pt | wc -l) of 20, score $(date +%T)"
$PY scripts/outlier_flows.py $OUT score
echo "end $(date +%T)"
