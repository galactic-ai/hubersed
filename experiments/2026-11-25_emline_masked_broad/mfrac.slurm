#!/bin/bash
# mfrac.py on one skx-dev node: surviving mass fraction of 1000 posterior draws of one finished refit
# step, with that step's FSPS build. Writes results/<exp>/<STEM>/mfrac.npz.
# Submit from the repository root:
#   STEP=<9|10> sbatch --export=ALL experiments/2026-11-25_emline_masked_broad/mfrac.slurm
#SBATCH -J mb_mfrac
#SBATCH -p skx-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:00:00
#SBATCH -A TG-PHY240056
#SBATCH -o /scratch/11006/nikhilgaruda/logs/mb_mfrac_%j.log
REPO=/work/11006/nikhilgaruda/ls6/research/hubersed
EXP=experiments/2026-11-25_emline_masked_broad
PY=/work2/11006/nikhilgaruda/stampede3/venvs/hubersed/bin/python
FSPS=/work/11006/nikhilgaruda/ls6/research/fsps_builds
STEP=${STEP:-9}
cd $REPO
R=/work/11006/nikhilgaruda/ls6/research
case $STEP in  # FSPS build and SPS_HOME of each step, as predict.slurm
    9 | 10) BUILD=c3k_er_afe_v3; SPS_HOME=$R/sps_home_er ;;
    *) echo "unknown STEP $STEP"; exit 1 ;;
esac
export SPS_HOME PYTHONPATH=$FSPS/$BUILD/fsps_site:$REPO/experiments/2026-10-15_broadline_free_amplitude:$REPO/experiments/2026-10-31_poco_c3k_er_dark_39633433328091196
export SPEC_DATA=/scratch/11006/nikhilgaruda/hubersed_data
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
export PYTHONFAULTHANDLER=1
echo "job $SLURM_JOB_ID step $STEP build $BUILD on $SLURM_JOB_NODELIST, repo $(git rev-parse --short HEAD), start $(date)"
grep -E "CommitLimit|Committed_AS|MemTotal" /proc/meminfo
sha256sum $EXP/fit.py $EXP/mfrac.py $EXP/mfrac.slurm experiments/2026-11-07_emline_ladder_39627770174637084/mfrac.py
(while sleep 120; do echo "mem $(date +%T) $(grep -E 'Committed_AS|MemAvailable' /proc/meminfo | tr -s ' ' | tr '\n' ' ')"; done) &
MON=$!
timeout --kill-after=60 3300 $PY $EXP/mfrac.py --step $STEP
status=$?
echo "python exit $status, end $(date)"
kill $MON
exit $status
