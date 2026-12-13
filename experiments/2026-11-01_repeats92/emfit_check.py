"""Check the AGN and emission-line labels of 23 of the 92 continuum outliers with EmFit DR1 (#17).

QUESTION: does EmFit DR1 confirm our visual and FastSpecFit labels (16 AGN, 5 star-forming, 2 weak
AGN by WHAN) for the sv3/bright spectrum, so they can leave the continuum sample?
HYPOTHESIS: none registered.
INPUTS: classes.tsv; desi_dr1.emfit on Astro Data Lab TAP, as 2026-10-31_emfit_39633322464249559.
BL candidates as Pucha+2026 sec 2 (2606.02699 S02_Data.tex:87), prob_broad >= 80, ha_b flux and
sigma S/N >= 3, ha_b_amplitude / nii_ha_noise >= 2; BPT lines at S/N >= 3, [NII] curves only.
SEED: none.
COMMAND: ``uv run --no-sync python experiments/2026-11-01_repeats92/emfit_check.py``.
RESULT: 20 of 23 have a row. Of the 15 sv3/bright rows, 10 agree (5 broad Ha, 2 BPT AGN, 3 SF),
14 and 24 are composite, 20, 33, 34 untested (one BPT line S/N < 3), none conflict.
Assumptions: EmFit MC flux errors are underestimated (Pucha+2025 erratum); the Halpha narrow/broad
split is degenerate for broad-line targets; the BL and S/N cuts set the yes/untested split.
FIGURES: results/2026-11-01_repeats92/ emfit_check.txt, emfit_rows.fits.
"""

# ruff: noqa: E402
raise SystemExit(
    "Retired 2026-12-13: the BPT AGN screen (hubersed.detect.line_screen.bpt) is removed; the AGN "
    "cut is in experiments/2026-12-12_factorized_outlier_flows/sample.py."
)
