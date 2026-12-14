"""Mock DESI spectra from the ladder step 5/6 model, for the outlier rerun.

SUPERSEDED BY: scripts/make_resolution_bank.py for the R bank; hubersed.mocks.priors for the prior.

Changed from the old mocks (src/hubersed/mocks/seds.py) are C3K ER with afe free, the ladder priors,
z ~ U(0.01, 0.6), a survey DR1 R per mock and free line columns. Subcommands ``rbank`` and ``run``.
COMMAND: ``sbatch experiments/2026-11-09_mocks_v2_outliers/mocks.slurm`` (see there).
OUTPUT: results/2026-11-09_mocks_v2_outliers/rbank.npz and mocks_<start>_<stop>.h5.
"""

raise SystemExit("Superseded: run scripts/make_resolution_bank.py instead.")
