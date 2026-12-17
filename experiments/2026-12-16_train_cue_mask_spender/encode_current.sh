#!/bin/bash
# Encode full spectra (no line zeroing) at S/N > 3 with the four June encoders: the noisy mocks of
# 2026-12-14_ubersed_mocks (MOCKS=ubersed) or 2026-12-14_ubersed_pop_ew (MOCKS=pop), or DESI SV3 bright.
# Latents go to $SCRATCH/cue_mask_spender/latents_current/<MOCKS>/<SET> or .../desi.
# Run from the repository root on a GPU node of your own, one SET per GPU:
# MOCKS=<ubersed|pop> SET=<train|cal> CUDA_VISIBLE_DEVICES=<0|1|2> bash experiments/2026-12-16_train_cue_mask_spender/encode_current.sh
# SET=desi CUDA_VISIBLE_DEVICES=<0|1|2> bash experiments/2026-12-16_train_cue_mask_spender/encode_current.sh
set -euo pipefail
# the Arrow cache of each dataset (about its size) goes to scratch, not the home quota on NFS
export HF_DATASETS_CACHE=$SCRATCH/hf_datasets_cache
L=$SCRATCH/cue_mask_spender/latents_current
PY=.venv/bin/python
case ${SET:?set SET to train, cal or desi} in
    train | cal)
        case ${MOCKS:?set MOCKS to ubersed or pop} in
            ubersed) DATA=$SCRATCH/ubersed_mocks/${SET}_noisy ;;
            pop) DATA=$SCRATCH/ubersed_pop_mocks/${SET}_noisy ;;
            *) echo "MOCKS must be ubersed or pop" >&2; exit 1 ;;
        esac
        NAME=prospector_noise_spec_ubersed OUT=$L/$MOCKS/$SET ;;
    desi) DATA=data/datasets/desi_sv3_bright_v1 NAME=spender_spec OUT=$L/desi ;;
    *) echo "SET must be train, cal or desi" >&2; exit 1 ;;
esac
$PY -c "import torch; assert torch.cuda.is_available(), 'no CUDA device'"
git log --oneline -1
mkdir -p "$OUT"
for t in cont15 cont10 15 10; do
    case $t in
        cont*) ck=data/checkpoints/spender_desi_cont_${t#cont}latent_zmax.pt ;;
        *) ck=data/checkpoints/spender_asc_run_${t}latent_zmax.pt ;;
    esac
    echo "== $SET $t $(date +%T)"
    $PY scripts/get_latent_space.py "$DATA" $ck "$OUT/${NAME}_${t}latent_snr3.h5" --snr_min 3
done
echo "== done $(date +%T)"
