"""Draw the redshifts of the calibration mocks from the DESI quality-cut sample.

Draws 384,000 redshifts with replacement from the 111,406 galaxies of the 12-12 quality-cut
sample, with their redshifts from the 12-13 both-pairs latents. SEED: default_rng(0).
COMMAND: ``uv run python experiments/2026-12-13_desi_matched_mocks/z_cal.py``.
"""

import numpy as np

from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-12-13_desi_matched_mocks"
OUT.mkdir(parents=True, exist_ok=True)
lat = np.load(PATHS["RESULTS"] / "2026-12-13_both_pairs_outlier_list" / "latents.npz")
sample = np.load(PATHS["RESULTS"] / "2026-12-12_factorized_outlier_flows" / "sample.npz")
z = lat["desi_cov"][np.isin(lat["desi_tid"], sample["target_id"]), 0]
np.save(OUT / "z_cal.npy", np.random.default_rng(0).choice(z, 384_000))
