"""Build a spender dataset of log10 noise spectra, sigma = norm / sqrt(w), for the BGS parent.

w is 1 on valid pixels and 0 on masked ones and at pixels 0 and 7780, where the decoder returns 0
at z = 0. z is 0 so spender fits the observed frame; the Redrock redshift is kept as z_true.
COMMAND: ``uv run python experiments/2026-12-10_sigma_spender/make_dataset.py``.
"""

import numpy as np
from datasets import Value
from spender.data.dataset import get_features, write_dataset

from hubersed.io.parquet import iter_batches
from hubersed.paths import PATHS

SOURCE = PATHS["DATA"] / "datasets" / "desi_sv3_bright_v1"
TARGET = PATHS["DATA"] / "datasets" / "desi_bgs_logsigma_v1"
PARENT = PATHS["RESULTS"] / "2026-11-20_bgs_parent_selection" / "parent_bgs.npz"
N_WAVE = 7781
counts = {"valid": 0, "negative": 0}


def batches(parent):
    """Yield dataset batches of the source rows with ``parent`` TARGETIDs, in source order."""
    for b in iter_batches(SOURCE, ["w", "norm", "z", "zerr", "target_id"], target_id=parent):
        norm = b["norm"].astype(np.float64)
        valid = b["w"] > 0
        valid[:, [0, N_WAVE - 1]] = False
        logsig = np.where(
            valid, np.log10(norm[:, None] / np.sqrt(np.where(valid, b["w"], 1.0))), 0.0
        )
        counts["valid"] += valid.sum()
        counts["negative"] += (logsig[valid] < 0).sum()
        yield {
            "spec": logsig,
            "w": valid,
            "z": np.zeros(norm.size),
            "zerr": b["zerr"],
            "norm": norm,
            "z_true": b["z"],
            "target_id": b["target_id"],
        }


features = get_features(N_WAVE, ["target_id"])
features["z_true"] = Value("float32")
splits = write_dataset(str(TARGET), batches(np.load(PARENT)["targetid"]), features, ["target_id"])
print(f"split counts {splits}")
print(f"valid pixels with log10 sigma < 0: {counts['negative'] / counts['valid']:.4f}")
