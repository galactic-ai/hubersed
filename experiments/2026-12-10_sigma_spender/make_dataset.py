"""Build a spender dataset of log10 noise spectra, sigma = norm / sqrt(w), for the BGS parent.

w is 1 on valid pixels and 0 on masked ones and at pixels 0 and 7780, where the decoder returns 0
at z = 0. z is 0 so spender fits the observed frame; the Redrock redshift is kept as z_true.
The code is in hubersed.mocks.noise.
COMMAND: ``uv run python experiments/2026-12-10_sigma_spender/make_dataset.py``.
"""

import numpy as np
from spender.data.dataset import write_dataset

from hubersed.mocks.noise import logsigma_batches, logsigma_features
from hubersed.paths import PATHS

SOURCE = PATHS["DATA"] / "datasets" / "desi_sv3_bright_v1"
TARGET = PATHS["DATA"] / "datasets" / "desi_bgs_logsigma_v1"
PARENT = PATHS["RESULTS"] / "2026-11-20_bgs_parent_selection" / "parent_bgs.npz"

parent = np.load(PARENT)["targetid"]
splits = write_dataset(
    str(TARGET), logsigma_batches(SOURCE, parent), logsigma_features(), ["target_id"]
)
print(f"split counts {splits}")
