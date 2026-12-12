#!/bin/bash
# Encode the sigma-noised baseline mocks (v2) at S/N > 3 with the five encoders. The DESI SV3 bright
# latents in data/latents/desi_sv3_bright_v1 come from the earlier version of this script.
# Run from the repo root on the Mac (mps):
#   bash experiments/2026-12-11_baseline_sigma_latents/encode.sh
set -euo pipefail
MOCKS=data/latents/mocks_cue_sigma_v2
mkdir -p $MOCKS
git log --oneline -1; shasum -a 256 scripts/get_latent_space.py
for t in cont15 cont10 6 10 15; do
    case $t in
        cont*) ck=data/checkpoints/spender_desi_cont_${t#cont}latent_zmax.pt ;;
        *) ck=data/checkpoints/spender_asc_run_${t}latent_zmax.pt ;;
    esac
    echo "== $t $(date +%T)"
    uv run python scripts/get_latent_space.py data/datasets/mocks_cue_sigma_v2 $ck \
        $MOCKS/prospector_noise_spec_cue_sigma_${t}latent_snr3.h5 --snr_min 3
done
echo "== done $(date +%T)"
