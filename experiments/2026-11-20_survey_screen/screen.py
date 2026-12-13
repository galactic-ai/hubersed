"""Screen the BGS Bright and Faint parent into the scored sample with the rules of validate.py.

Steps: median per-pixel S/N > 3 over pixels with w > 0, from desi_sv3_bright_v1; a FastSpecFit
row; VAC z in [0.01, 0.6]; |z - z_VAC| / (1 + z_VAC) <= 0.01; then Gaia star, SGA, PSF with weak
gas, BPT AGN and shred as in validate.py. Targets outside the 2026-09 screened set get new inputs:
Gaia DR3 within 2 arcsec from the ESA archive gaiadr3.gaia_source, renamed to the VizieR columns
of the 2026-09 file, and Legacy Surveys DR9 type from the Legacy Survey viewer catalog, both
cached in results/2026-11-20_survey_screen/inputs.
COMMAND: ``uv run python experiments/2026-11-20_survey_screen/screen.py``. With ``--vac`` and
``--out`` it screens with another FastSpecFit file into another folder, reusing the S/N cache.
OUTPUT: results/2026-11-20_survey_screen/scored_bgs.npz, snr_parent.npz and screen.txt.
RESULT: 105,118 scored from the 250,987 parent (114,019 with S/N > 3). Of the old 104,990, 104,903
stay and 87 leave; 215 are new. New inputs: Gaia for 237 targets, morphology for 118.
Assumptions: shred rule of validate.py (5 boundary pairs differ from 2026-09); Gaia from the ESA
archive, not CDS XMatch, for the 237.
"""

# ruff: noqa: E402
raise SystemExit(
    "Retired 2026-12-12: the Gaia DR3, SGA and PSF weak-gas screens are dropped; the sample "
    "cuts are in experiments/2026-12-12_factorized_outlier_flows/sample.py. The BPT AGN screen is "
    "retired too. The shred code here is kept as the reference for that cut."
)
