#!/bin/bash
# Short CPU runs of spender's train/train_DESI.py on the log sigma dataset, with one and two processes.
# Each run is stopped after its epoch-10 checkpoint; check_smoke.py then reloads both checkpoints.
# Usage: SPENDER_DIR=<spender checkout> bash experiments/2026-12-10_sigma_spender/smoke_test.sh
set -uo pipefail
: "${SPENDER_DIR:?set SPENDER_DIR to the spender checkout}"
DATA=data/datasets/desi_bgs_logsigma_v1
OUT=results/2026-12-10_sigma_spender/smoke
FLAGS=(-n 10 -zmax 0 --speculator -b 32 -l 2 -v)
mkdir -p "$OUT"
export ACCELERATE_USE_CPU=1

run() {
    local name=$1
    shift
    "$@" "$SPENDER_DIR/train/train_DESI.py" "$DATA" "$OUT/$name.pt" "${FLAGS[@]}" > "$OUT/$name.log" 2>&1 &
    local pid=$!
    until grep -q "Epoch: 11$" "$OUT/$name.log" || ! kill -0 "$pid" 2> /dev/null; do sleep 5; done
    kill "$pid" 2> /dev/null
    wait "$pid"
    echo "$name: exit $? (143 means stopped after epoch 10)"
}

run one uv run python
run two uv run torchrun --nproc_per_node 2
uv run python experiments/2026-12-10_sigma_spender/check_smoke.py
