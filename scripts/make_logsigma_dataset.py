"""Write the spender dataset of DESI log10 sigma spectra for a list of TARGETIDs.

Run it as ``uv run python scripts/make_logsigma_dataset.py --source data/datasets/<desi>
--parent TARGETIDS.npz --out data/datasets/<name>``. TARGETIDS.npz holds them as ``targetid``.
"""

import argparse
from pathlib import Path

import numpy as np
from spender.data.dataset import write_dataset

from hubersed.mocks.noise import logsigma_batches, logsigma_features

ap = argparse.ArgumentParser(description="Write a dataset of DESI log10 sigma spectra.")
ap.add_argument("--source", type=Path, required=True, help="DESI spender Parquet dataset")
ap.add_argument("--parent", type=Path, required=True, help="npz with the TARGETIDs as targetid")
ap.add_argument("--out", type=Path, required=True, help="dataset to write")
args = ap.parse_args()

batches = logsigma_batches(args.source, np.load(args.parent)["targetid"])
splits = write_dataset(str(args.out), batches, logsigma_features(), ["target_id"])
print(f"split counts {splits}")
