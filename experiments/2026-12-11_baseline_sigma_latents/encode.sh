#!/bin/bash
# Encode DESI SV3 bright and the sigma-noised baseline mocks at S/N > 3 with the five encoders.
# The DESI files are compared with the existing data/latents/spender_spec_*latent_snr3.h5 in
# analysis.py. Run from the repo root on the Mac (mps):
#   bash experiments/2026-12-11_baseline_sigma_latents/encode.sh
set -euo pipefail
DESI=data/latents/desi_sv3_bright_v1
MOCKS=data/latents/mocks_cue_sigma_v1
mkdir -p $DESI $MOCKS
git log --oneline -1; shasum -a 256 scripts/get_latent_space.py
for t in cont15 cont10 6 10 15; do
    case $t in
        cont*) ck=data/checkpoints/spender_desi_cont_${t#cont}latent_zmax.pt ;;
        *) ck=data/checkpoints/spender_asc_run_${t}latent_zmax.pt ;;
    esac
    for pair in "data/datasets/desi_sv3_bright_v1 $DESI/spender_spec_${t}latent_snr3.h5" \
        "data/datasets/mocks_cue_sigma_v1 $MOCKS/prospector_noise_spec_cue_sigma_${t}latent_snr3.h5"; do
        set -- $pair
        echo "== $t $1 $(date +%T)"
        uv run python scripts/get_latent_space.py "$1" $ck "$2" --snr_min 3
    done
done
echo "== done $(date +%T)"
