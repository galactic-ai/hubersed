#!/bin/bash
#SBATCH -J desi_matched_mocks
#SBATCH -p normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 128
#SBATCH -o results/2026-12-13_desi_matched_mocks/mocks_%j.log
# Make MILES + Cue training mocks (500k, uniform z, seed 1) and calibration mocks (384k, z from
# z_cal.npy, seed 2) with the current generator, then add sigma-flow noise with the same seeds.
# Calibration target_ids start at 500,736 (489 noise blocks), so no target_id repeats.
# Submit from the repository root, with PYTHONPATH on a MILES + MIST python-fsps build and
# SPS_HOME on its data:
# sbatch -A <account> -t <time> experiments/2026-12-13_desi_matched_mocks/mocks.slurm
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${SPS_HOME:?set SPS_HOME}"
PY=.venv/bin/python
EXP=results/2026-12-13_desi_matched_mocks
OUT=$SCRATCH/desi_matched_mocks
mkdir -p "$OUT"
# Fewer XLA threads per process. The SED workers also pin themselves to one core each.
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
SED_WORKERS=64  # up to 2.8 GB per process on ls6, 256 GB per node; 96 ran out of memory
NOISE_WORKERS=$((SLURM_CPUS_ON_NODE - 2))
git log --oneline -1
$PY -c "import fsps, sys; lib = fsps.StellarPopulation(zcontinuous=1).libraries
print(fsps.__file__, lib); sys.exit(lib[:2] != (b'mist', b'miles'))"
echo "SED workers $SED_WORKERS, noise workers $NOISE_WORKERS on $(hostname), start $(date)"
/usr/bin/time -v $PY scripts/make_model_seds.py -n 500000 -o "$OUT/train_seds.h5" --seed 1 \
    --workers $SED_WORKERS
/usr/bin/time -v $PY scripts/make_model_seds.py -n 384000 -o "$OUT/cal_seds.h5" --seed 2 \
    --workers $SED_WORKERS --z "$EXP/z_cal.npy"
for set in train cal; do
    seed=$([ $set = train ] && echo 1 || echo 2)
    start=$([ $set = train ] && echo 0 || echo 500736)
    /usr/bin/time -v $PY scripts/make_prospector_noisy_sed.py --input "$OUT/${set}_seds.h5" \
        --outdir "$OUT/${set}_noisy" --workers $NOISE_WORKERS --seed $seed --start $start
done
ls -la "$OUT"
echo "end $(date)"
