"""Rebuild the 94 common continuum outliers from the seed 0 flows and the 2026-09-04 screen CSVs.

Applies the issue #10 cuts, in order, to galaxies both seed 0 continuum flows flag. The *_v2.csv
screens have no surviving code, so counts are checked against #10 and screened_outliers_v4.npz.
COMMAND: ``uv run --no-sync python experiments/2026-10-31_spectrum_qa_cont_outliers/sample.py``.
OUTPUT: results/2026-10-31_spectrum_qa_cont_outliers/sample94.npz and sample94.txt.
"""

# ruff: noqa: E402
raise SystemExit(
    "Retired 2026-12-12: the Gaia DR3, SGA and PSF weak-gas screens are dropped; the sample "
    "cuts are in experiments/2026-12-12_factorized_outlier_flows/sample.py."
)
