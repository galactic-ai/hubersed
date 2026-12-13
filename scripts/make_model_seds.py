"""Make baseline mock DESI spectra, drawing each mock's parameters from the baseline prior.

Run as ``uv run python scripts/make_model_seds.py -n 500000 -o MOCKS.h5``. The work is done by
``hubersed.mocks.seds.write_mock_seds``; the prior is ``hubersed.mocks.priors.baseline_params``.
Before 2026-12-11 the parameters were drawn first into an npz by get_stochastic_priors.py
(git history).
"""

import argparse
from pathlib import Path

import numpy as np

from hubersed.mocks.seds import write_mock_seds

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Make baseline mock DESI spectra.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("-n", "--sample-size", type=int, required=True, help="number of mocks")
    p.add_argument("-o", "--out", type=Path, required=True, help="h5 file to write")
    p.add_argument("--seed", type=int, default=42, help="seed of the per-mock generators")
    p.add_argument("-f", "--force", action="store_true", help="overwrite the h5 if it exists")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--chunk-size", type=int, default=500)
    p.add_argument("--z", type=Path, help="npy file of one redshift per mock (default: uniform)")
    args = p.parse_args()
    if args.out.exists() and not args.force:
        raise SystemExit(f"refusing to overwrite {args.out}; pass --force if you mean it")
    z = None if args.z is None else np.load(args.z)
    write_mock_seds(args.out, args.sample_size, args.seed, args.workers, args.chunk_size, z)
