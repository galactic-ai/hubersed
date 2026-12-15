#!/bin/bash
# Encode the noisy UberSED mocks of noise.sh, or the DESI SV3 bright spectra, with the four encoders
# of 2026-12-13_desi_matched_mocks/encode.sh at S/N > 3, with the lines the fits mask at flux 0.
# OUT is mocks.sh's OUT; the latents go to OUT/latents_masked.
# Run from the repository root on a GPU node of your own, after noise.sh, one SET per GPU:
# SET=<train|cal|desi> CUDA_VISIBLE_DEVICES=<0|1|2> bash experiments/2026-12-14_ubersed_mocks/encode.sh
set -euo pipefail
# the Arrow cache of each dataset (about its size) goes to scratch, not the home quota on NFS
export HF_DATASETS_CACHE=$SCRATCH/hf_datasets_cache
RUN=${OUT:-$SCRATCH/ubersed_mocks}
PY=.venv/bin/python
case ${SET:?set SET to train, cal or desi} in
    train | cal) DATA=$RUN/${SET}_noisy NAME=prospector_noise_spec_ubersed ;;
    desi) DATA=data/datasets/desi_sv3_bright_v1 NAME=spender_spec ;;
    *) echo "SET must be train, cal or desi" >&2; exit 1 ;;
esac
OUT=$RUN/latents_masked/$SET
$PY -c "import torch; assert torch.cuda.is_available(), 'no CUDA device'"
git log --oneline -1
mkdir -p "$OUT"
for t in cont15 cont10 15 10; do
    case $t in
        cont*) ck=data/checkpoints/spender_desi_cont_${t#cont}latent_zmax.pt ;;
        *) ck=data/checkpoints/spender_asc_run_${t}latent_zmax.pt ;;
    esac
    echo "== $SET $t $(date +%T)"
    $PY scripts/get_latent_space.py "$DATA" $ck "$OUT/${NAME}_${t}latent_snr3.h5" --snr_min 3 \
        --mask_lines
done
echo "== done $(date +%T)"
