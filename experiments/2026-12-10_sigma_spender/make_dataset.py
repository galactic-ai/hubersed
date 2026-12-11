"""Build a spender dataset of log10 noise spectra, sigma = norm / sqrt(w), for the BGS parent.

w is 1 on valid pixels and 0 on masked ones and at pixels 0 and 7780, where the decoder returns 0
at z = 0. z is 0 so spender fits the observed frame; the Redrock redshift is kept as z_true.
COMMAND: ``uv run python experiments/2026-12-10_sigma_spender/make_dataset.py``.
"""

import glob

import numpy as np
import pyarrow.parquet as pq
from datasets import Value
from spender.data.dataset import get_features, write_dataset

from hubersed.paths import PATHS

SOURCE = PATHS["DATA"] / "datasets" / "desi_sv3_bright_v1"
TARGET = PATHS["DATA"] / "datasets" / "desi_bgs_logsigma_v1"
PARENT = PATHS["RESULTS"] / "2026-11-20_bgs_parent_selection" / "parent_bgs.npz"
N_WAVE = 7781
counts = {"valid": 0, "negative": 0}


def batches(parent):
    """Yield one dataset batch per source row group, restricted to the ``parent`` TARGETIDs."""
    for path in sorted(glob.glob(str(SOURCE / "data" / "*.parquet"))):
        pf = pq.ParquetFile(path)
        for i in range(pf.num_row_groups):
            t = pf.read_row_group(i, columns=["w", "norm", "z", "zerr", "target_id"])
            keep = np.isin(t["target_id"].to_numpy(), parent)
            w = t["w"].combine_chunks().values.to_numpy().reshape(len(t), N_WAVE)[keep]
            norm = t["norm"].to_numpy()[keep].astype(np.float64)
            valid = w > 0
            valid[:, [0, N_WAVE - 1]] = False
            logsig = np.where(
                valid, np.log10(norm[:, None] / np.sqrt(np.where(valid, w, 1.0))), 0.0
            )
            counts["valid"] += valid.sum()
            counts["negative"] += (logsig[valid] < 0).sum()
            yield {
                "spec": logsig,
                "w": valid,
                "z": np.zeros(keep.sum()),
                "zerr": t["zerr"].to_numpy()[keep],
                "norm": norm,
                "z_true": t["z"].to_numpy()[keep],
                "target_id": t["target_id"].to_numpy()[keep],
            }


features = get_features(N_WAVE, ["target_id"])
features["z_true"] = Value("float32")
splits = write_dataset(str(TARGET), batches(np.load(PARENT)["targetid"]), features, ["target_id"])
print(f"split counts {splits}")
print(f"valid pixels with log10 sigma < 0: {counts['negative'] / counts['valid']:.4f}")
