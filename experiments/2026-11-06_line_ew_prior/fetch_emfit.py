"""Save the EmFit line fluxes of every DR1 SV3 bright spectrum from the Astro Data Lab.

SUPERSEDED BY: scripts/make_line_ew_limits.py; only the dropped EmFit table used this file.

Queries desi_dr1.emfit in HEALPix chunks. Chunks in emfit_chunks/ let a rerun resume.
COMMAND: from the repository root,
``uv run --no-sync python experiments/2026-11-06_line_ew_prior/fetch_emfit.py``.
OUTPUT: results/2026-11-06_line_ew_prior/emfit_sv3_bright.fits.
"""

raise SystemExit("Superseded: run scripts/make_line_ew_limits.py instead.")
