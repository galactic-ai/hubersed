"""Write the upper limits W of the line columns' EW priors into the package.

Run as ``uv run python scripts/make_line_ew_limits.py``. The work is done by
``hubersed.sps.line_ew_limits.ion_ew_limits``. Moved from experiments/2026-11-06_line_ew_prior, which
used FastSpecFit v3.0 and raised W to the largest outlier EW; this uses v4.0 and the percentile only.
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from hubersed.paths import PATHS
from hubersed.sps.line_ew_limits import ION_LIMITS, ion_ew_limits

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Write the line column EW limits.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--fastspec",
        type=Path,
        default=PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits",
    )
    p.add_argument(
        "--parent",
        type=Path,
        default=PATHS["DATA"] / "latents" / "spender_spec_10latent_snr3.h5",
        help="h5 whose target_ids are the parent sample (median pixel S/N > 3)",
    )
    p.add_argument("-o", "--out", type=Path, default=ION_LIMITS)
    args = p.parse_args()
    with h5py.File(args.parent) as h:
        parent = np.asarray(h["target_ids"])
    limits = ion_ew_limits(args.fastspec, parent)
    args.out.write_text(json.dumps(limits, indent=1) + "\n")
    print("\n".join(f"{ion:14} {w:8.1f}" for ion, w in limits.items()))
