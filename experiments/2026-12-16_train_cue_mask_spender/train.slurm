#!/bin/bash
#SBATCH -J cue_mask_spender
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 48:00:00
#SBATCH --array=0-3
#SBATCH -o %x_%A_%a.out
# Train the four Cue-mask spenders, one per array task, on the 3 GPUs of one node.
# Usage: sbatch -A <account> --export=ALL,SPENDER_DIR=..,VENV=..,DATADIR=.. train.slurm
set -euo pipefail
case $SLURM_ARRAY_TASK_ID in
    0) OUT=spender_asc_run_cue_10latent_zmax.pt FLAGS="-n 10 -q" ;;
    1) OUT=spender_asc_run_cue_15latent_zmax.pt FLAGS="-n 15 -q" ;;
    2) OUT=spender_desi_cont_cue_10latent_zmax.pt FLAGS="-n 10 -q -e" ;;
    3) OUT=spender_desi_cont_cue_15latent_zmax.pt FLAGS="-n 15 -q -e" ;;
esac
MAX_MINUTES="${MAX_MINUTES:-0}"  # > 0 stops after that many minutes, for a timing run
source "$VENV/bin/activate"
cd "$SPENDER_DIR"
git log --oneline -1
nvidia-smi -L
echo "task $SLURM_ARRAY_TASK_ID: $OUT $FLAGS"
rc=0
timeout "${MAX_MINUTES}m" accelerate launch --multi_gpu --num_processes 3 train/train_DESI.py \
    "$DATADIR" "$OUT" $FLAGS -a -s -c -zmax 0.6 -b 256 -v || rc=$?
if [ "$rc" -eq 124 ]; then
    echo "stopped after $MAX_MINUTES minutes"
    rc=0
fi
exit "$rc"
