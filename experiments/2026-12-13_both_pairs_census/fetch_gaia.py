"""Gaia DR3 sources within 5 arcsec of each outlier of sample.py, as the 2026-11-24 census.

SUPERSEDED: the census tags are redone from 2026-12-17_outlier_cutouts; the code is in the git history.

One upload join on the ESA Gaia archive; which sources are stars is decided in seed.py.
INPUTS: sample.tsv here, data/fastspecfit_v4.0/fastspec-iron-sv3-bright.fits for positions.
COMMAND: ``uv run python experiments/2026-12-13_both_pairs_census/fetch_gaia.py``.
OUTPUT: results/2026-12-13_both_pairs_census/gaia5.fits.
RESULT: 2026-12-13. 1,226 Gaia sources within 5 arcsec of 1,104 of the 3,899 targets.
"""

raise SystemExit("Superseded: see experiments/2026-12-17_outlier_cutouts.")
