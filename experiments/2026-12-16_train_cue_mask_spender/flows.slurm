#!/bin/bash
#SBATCH -J cue_mask_flows
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 08:00:00
#SBATCH -o results/2026-12-16_train_cue_mask_spender/flows_%j.out
# Run flows.sh for one encoder and mock set on the 3 GPUs of one node.
# Usage, from the repository root:
# sbatch -A <account> --export=ALL,ENC=<current|cue>,MOCKS=<ubersed|pop> experiments/2026-12-16_train_cue_mask_spender/flows.slurm
set -euo pipefail
echo "ENC=$ENC MOCKS=$MOCKS"
bash experiments/2026-12-16_train_cue_mask_spender/flows.sh
