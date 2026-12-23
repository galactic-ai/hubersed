#!/bin/bash
# Encode the DESI SV3 bright spectra and the MILES + Cue training and calibration mocks at S/N > 3
# with the four encoders. The DESI latents were made one day earlier with the same command.
# Run from the repo root on the Mac (mps):
#   bash experiments/2026-12-13_desi_matched_mocks/encode.sh
set -euo pipefail
git log --oneline -1; shasum -a 256 scripts/get_latent_space.py
for set in desi_sv3_bright_v1 mocks_miles_cue_train mocks_miles_cue_cal; do
    out=data/latents/$set
    mkdir -p $out
    name=$([ $set = desi_sv3_bright_v1 ] && echo spender_spec || echo prospector_noise_spec_miles_cue)
    for t in cont15 cont10 15 10; do
        case $t in
            cont*) ck=data/checkpoints/spender_desi_cont_${t#cont}latent_zmax.pt ;;
            *) ck=data/checkpoints/spender_asc_run_${t}latent_zmax.pt ;;
        esac
        echo "== $set $t $(date +%T)"
        uv run python scripts/get_latent_space.py data/datasets/$set $ck \
            $out/${name}_${t}latent_snr3.h5 --snr_min 3
    done
done
echo "== done $(date +%T)"
