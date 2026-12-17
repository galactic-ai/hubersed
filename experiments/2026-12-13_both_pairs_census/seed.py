"""Measured columns for each outlier of sample.py, as the 2026-11-24 census seed.py, vectorised.

SUPERSEDED: the census tags are redone from 2026-12-17_outlier_cutouts; the code is in the git history.

Screen (Gaia star G < 20 within 5 arcsec, fibre 2675 or 2676), FastSpecFit v4.0 line class, BPT and
WHAN, qa_bits (OR of tile-QA QAFIBERSTATUS over the target's tiles) and the EmFit broad probability.
INPUTS: sample.tsv and gaia5.fits here, data/iron_tileqa, data/fastspecfit_v4.0,
results/2026-11-10_line_width_split/emfit_widths_sv3_bright.fits.
COMMAND: ``uv run python experiments/2026-12-13_both_pairs_census/seed.py``.
OUTPUT: results/2026-12-13_both_pairs_census/census.tsv, one row per sample.tsv row.
"""

raise SystemExit("Superseded: see experiments/2026-12-17_outlier_cutouts.")
