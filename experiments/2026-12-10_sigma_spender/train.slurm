#!/bin/bash
#SBATCH -J sigma_spender
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 48:00:00
#SBATCH -o %x_%j.out
# Train the 10-latent log sigma spender on the 3 GPUs of one node.
# Usage: sbatch -A <account> --export=ALL,SPENDER_DIR=..,VENV=..,DATADIR=..,OUT=..,BATCH=.. train.slurm
# MAX_MINUTES > 0 stops training after that many minutes and exits 0, for a timing run.
set -euo pipefail
: "${SPENDER_DIR:?}" "${VENV:?}" "${DATADIR:?}" "${OUT:?}" "${BATCH:?}"
MAX_MINUTES="${MAX_MINUTES:-0}"
source "$VENV/bin/activate"
python -c "import datasets" 2> /dev/null || pip install "datasets>=4.0" pyarrow
cd "$SPENDER_DIR"
git log --oneline -1
nvidia-smi -L
rc=0
timeout "${MAX_MINUTES}m" accelerate launch --multi_gpu --num_processes 3 train/train_DESI.py \
    "$DATADIR" "$OUT" -n 10 -zmax 0 --speculator -b "$BATCH" -v || rc=$?
if [ "$rc" -eq 124 ]; then
    echo "stopped after $MAX_MINUTES minutes"
    rc=0
fi
exit "$rc"
