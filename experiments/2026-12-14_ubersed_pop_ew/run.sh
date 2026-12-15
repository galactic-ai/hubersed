#!/bin/bash
# Run one step of the population broad EW mocks with the scripts of 2026-12-14_ubersed_mocks, same
# seeds, bank and SSP cache, so each mock differs from its 12-14 twin in the four broad EWs alone.
# DESI latents are the 12-14 ones. Each step takes that script's variables and a node of its own:
# STEP=mocks SET=<train|cal> BANK=<bank.npz> CACHE=<ssp_cache.npz> WORKERS=<n> bash run.sh
# STEP=noise SET=<train|cal> BANK=<bank.npz> WORKERS=<n> bash run.sh
# STEP=encode SET=<train|cal> CUDA_VISIBLE_DEVICES=<0|1|2> bash run.sh
# STEP=flows bash run.sh 2>&1 | tee results/2026-12-14_ubersed_pop_ew/flows.log
# with run.sh at experiments/2026-12-14_ubersed_pop_ew/run.sh, from the repository root.
set -euo pipefail
D=experiments/2026-12-14_ubersed_mocks
RUN=$SCRATCH/ubersed_pop_mocks
case ${STEP:?set STEP to mocks, noise, encode or flows} in
    mocks | noise | encode) PRIOR=ubersed_pop OUT=$RUN bash $D/$STEP.sh ;;
    flows) LATENTS=$RUN/latents_masked OUT=results/2026-12-14_ubersed_pop_ew bash $D/flows.sh ;;
    *) echo "STEP must be mocks, noise, encode or flows" >&2; exit 1 ;;
esac
