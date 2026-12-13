#!/bin/bash
#SBATCH -J both_pairs_flows
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -o results/2026-12-13_both_pairs_outlier_list/fits_%A_%a.log
# Fit the 20 flows of fit.py (four latent sets, seeds 0 to 4) on the three A100s of one node.
# As an array of n tasks, task k fits every n-th flow from k, so n nodes share the 20.
# Submit from the repository root, for example sbatch -p gpu-a100 -t 07:00:00 fits.slurm,
# after fit.py split has written latents.npz.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
EXP=experiments/2026-12-13_both_pairs_outlier_list
OUT=results/2026-12-13_both_pairs_outlier_list
n=${SLURM_ARRAY_TASK_COUNT:-1}
k=${SLURM_ARRAY_TASK_ID:-0}
mine=()
i=0
for seed in 0 1 2 3 4; do
  for set in cont15 15 cont10 10; do
    [ $((i % n)) = "$k" ] && mine+=("$set $seed")
    i=$((i + 1))
  done
done
for gpu in 0 1 2; do
  (
    for j in "${!mine[@]}"; do
      [ $((j % 3)) = "$gpu" ] || continue
      read -r set seed <<< "${mine[$j]}"
      CUDA_VISIBLE_DEVICES=$gpu python "$EXP/fit.py" fit "$set" "$seed" > "$OUT/fit_${set}_s${seed}.log" 2>&1
    done
  ) &
done
wait
ls -la "$OUT"/flow_*.pt
