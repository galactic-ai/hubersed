"""Screen the BGS parent with the FastSpecFit Iron VAC v4.0 instead of v2.1 and compare.

QUESTION: does moving from VAC v2.1 to v4.0 change the 105,118 scored sample, and which galaxies,
outliers and case studies does it move?
HYPOTHESIS: changes sit near the line S/N thresholds of the weak-gas and BPT steps, a few hundred
galaxies at most; both case studies stay.
INPUTS: data/fastspecfit_v4.0/fastspec-iron-sv3-bright.fits (v4.0, fastspecfit 3.6.1,
chabrier-2.2.0, sha256 as in DESI's v4.0 catalogs sum file); data/fastspec-iron-sv3-bright.fits
(v2.1); the rules, S/N cache and inputs of 2026-11-20_survey_screen; the outliers of
2026-11-20_bgs_rescore.
SEED: none.
COMMAND: ``uv run python experiments/2026-11-23_vac_v4_screen/analysis.py``.
RESULT: v4.0 scores 105,339 against 105,118 for v2.1, with 104,635 in both. Steps 1 to 6 give the
same counts. All changes are at the last steps: 483 leave as BPT AGN under v4.0, and 704 enter
(691 were BPT AGN under v2.1, 13 PSF with weak gas). 8 of the 301 baseline outliers and 1 of the
173 v2 outliers leave; both case studies stay. Median Halpha flux v4.0/v2.1 is 1.020 over 59,012
galaxies. The hypothesis holds for where the changes sit, not for their size (1,187 swaps).
FIGURES: none (analysis.txt, screen.txt and scored_bgs.npz per version).
Assumptions: same rules and thresholds; Gaia and morphology of new targets from the same services
as 2026-11-20, queried 2026-11-23; v4.0 line fluxes are the same quantity as v2.1 (same columns).
The 704 that enter have no outlier score yet.
"""

# ruff: noqa: E402
raise SystemExit(
    "Retired 2026-12-12: the Gaia DR3, SGA and PSF weak-gas screens are dropped; the sample "
    "cuts are in experiments/2026-12-12_factorized_outlier_flows/sample.py."
)
