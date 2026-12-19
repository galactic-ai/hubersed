#!/bin/bash
#SBATCH -J ssp_cache
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:40:00
# Build and check the SSP cache of a python-fsps build on one node. The C3K ER build with
# [alpha/Fe] took 14 minutes with 10 processes on a 256 GB node.
# Submit from the repository root, with PYTHONPATH on the python-fsps build and SPS_HOME on its data:
# sbatch -A <account> -p <partition> --export=ALL,CACHE=<cache.npz> builds/build_ssp_cache.slurm
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${PYTHONPATH:?set PYTHONPATH}" "${SPS_HOME:?set SPS_HOME}" "${CACHE:?set CACHE}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
git log --oneline -1
/usr/bin/time -v .venv/bin/python builds/build_ssp_cache.py "$CACHE" --processes 10
