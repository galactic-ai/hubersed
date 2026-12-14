"""How large are emission-line equivalent widths in DR1 SV3 bright, for a data-based line prior?

SUPERSEDED BY: scripts/make_line_ew_limits.py, which writes the W limits with FastSpecFit v4.0.

QUESTION: per line, what are the max and 99.9th and 99.99th percentile rest-frame EW in FastSpecFit
v3.0 and EmFit, for the parent sample (median pixel S/N > 3) and for the outliers?
HYPOTHESIS: none registered.
INPUTS: data/fastspecfit_v3.0/fastspec-iron-sv3-bright.fits, emfit_sv3_bright.fits (extract_emfit.py
or fetch_emfit.py) in the results folder, results/prescreened_outliers_postsimbad.npz.
SEED: none.
COMMAND: ``uv run --no-sync python experiments/2026-11-06_line_ew_prior/analysis.py``.
RESULT: 2026-11-07, ew_prior.txt. FastSpecFit 99.99th percentiles in 114,136 galaxies are Halpha
544 A, [OIII]5007 518, Hbeta 143. Outliers exceed them in Halpha (1024) and [OIII]5007 (733).
Assumptions: EmFit EW on the FSF continuum; SV3 bright; EmFit v2.3.1.
FIGURES: results/2026-11-06_line_ew_prior/ ew_prior.txt, ew_limits.json, ion_limits.json and
ew_hist.png.
"""

raise SystemExit("Superseded: run scripts/make_line_ew_limits.py instead.")
