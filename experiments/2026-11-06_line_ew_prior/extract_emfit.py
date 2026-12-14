"""Save the SV3 bright rows of the EmFit DR1 VAC v2.3.1 with the line fluxes analysis.py uses.

SUPERSEDED BY: scripts/make_line_ew_limits.py; only the dropped EmFit table used this file.

Replaces fetch_emfit.py when Data Lab is down. Reads emfit-dr1-v2.3.1.fits, columns lower-cased.
COMMAND: through extract_emfit.slurm,
``python extract_emfit.py <vac.fits> <out.fits>``.
OUTPUT: <out.fits>, copied to results/2026-11-06_line_ew_prior/emfit_sv3_bright.fits.
"""

raise SystemExit("Superseded: run scripts/make_line_ew_limits.py instead.")
