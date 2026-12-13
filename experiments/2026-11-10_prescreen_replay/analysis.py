"""Where the Tang et al. star-forming galaxies leave our parent sample.

QUESTION: of the 1,199 DESI x COSMOS2020 star-forming galaxies of Tang et al. (arXiv:2611.02580),
how many are in our parent (prescreened_sample_v1.npz, 104,990), and which step removes the rest?
HYPOTHESIS: none stated before the check.
INPUTS: prescreen_steps.npz (replay.py), tang_zpix.fits (fetch.py), tang_desi_targetid.txt
(from the authors), data/fastspec-iron-sv3-bright.fits.
SEED: none.
COMMAND: ``uv run python experiments/2026-11-10_prescreen_replay/analysis.py``.
RESULT: 503 of 1,199 have an SV3 bright spectrum and 281 are in the parent. Of the other 222, 210
fail the latent S/N > 3 cut, 2 are not in the dataset and the prescreen removes 10.
Assumptions: the dataset_z_snr.npz S/N is the latent cut S/N (they agree to 0.002 at the threshold).
FIGURES: none (table only).
"""

# ruff: noqa: E402
raise SystemExit(
    "Retired 2026-12-12: the Gaia DR3, SGA and PSF weak-gas screens are dropped; the sample "
    "cuts are in experiments/2026-12-12_factorized_outlier_flows/sample.py."
)
