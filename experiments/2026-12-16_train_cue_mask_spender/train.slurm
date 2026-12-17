#!/bin/bash
#SBATCH -J cue_mask_spender
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 48:00:00
#SBATCH -o %x_%j.out
# Train one spender with the Cue lines masked in the loss, on the 3 GPUs of one node, batch 256 per GPU.
# Flags as the June runs (-a -s -c -zmax 0.6) plus -q; the continuum encoder also gets -e.
# KIND=full writes spender_asc_run_cue_<N>latent_zmax.pt, KIND=cont spender_desi_cont_cue_<N>latent_zmax.pt.
# Needs spender/data/cue_emlines_info.dat in SPENDER_DIR. DATADIR is desi_sv3_bright_v1.
# Usage: sbatch -A <account> -J <name> --export=ALL,KIND=<full|cont>,N=<10|15>,SPENDER_DIR=..,VENV=..,DATADIR=.. train.slurm
# MAX_MINUTES > 0 stops training after that many minutes and exits 0, for a timing run.
set -euo pipefail
: "${KIND:?}" "${N:?}" "${SPENDER_DIR:?}" "${VENV:?}" "${DATADIR:?}"
case $KIND in
    full) OUT=spender_asc_run_cue_${N}latent_zmax.pt MASKS="-q" ;;
    cont) OUT=spender_desi_cont_cue_${N}latent_zmax.pt MASKS="-q -e" ;;
    *) echo "KIND must be full or cont" >&2; exit 1 ;;
esac
MAX_MINUTES="${MAX_MINUTES:-0}"
source "$VENV/bin/activate"
python -c "import datasets" 2> /dev/null || pip install "datasets>=4.0" pyarrow
cd "$SPENDER_DIR"
git log --oneline -1
nvidia-smi -L
rc=0
timeout "${MAX_MINUTES}m" accelerate launch --multi_gpu --num_processes 3 train/train_DESI.py \
    "$DATADIR" "$OUT" -n "$N" -a -s -c -zmax 0.6 $MASKS -b 256 -v || rc=$?
if [ "$rc" -eq 124 ]; then
    echo "stopped after $MAX_MINUTES minutes"
    rc=0
fi
exit "$rc"
