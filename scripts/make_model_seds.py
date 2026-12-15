"""Make baseline or UberSED mock DESI spectra, drawing each mock's parameters from its prior.

Run as ``uv run python scripts/make_model_seds.py -n 500000 -o MOCKS.h5`` for baseline mocks; add
``--prior ubersed --bank BANK.npz`` for UberSED mocks (``--prior ubersed_pop`` draws their broad EWs
from ``population_broad_ew``), with SPS_HOME and python-fsps of the C3K ER
build. The work is done by ``hubersed.mocks.seds.write_mock_seds``; the priors are
``hubersed.mocks.priors.baseline_params`` and ``ubersed_params``. The workers are forked, so
export OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1 before the run.
Before 2026-12-11 the parameters were drawn first into an npz by get_stochastic_priors.py
(git history).
"""

import argparse
from pathlib import Path

import numpy as np

from hubersed.mocks.seds import write_mock_seds

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Make baseline or UberSED mock DESI spectra.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("-n", "--sample-size", type=int, required=True, help="number of mocks")
    p.add_argument("-o", "--out", type=Path, required=True, help="h5 file to write")
    p.add_argument("--seed", type=int, default=42, help="seed of the per-mock generators")
    p.add_argument("-f", "--force", action="store_true", help="overwrite the h5 if it exists")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--chunk-size", type=int, default=500)
    p.add_argument("--z", type=Path, help="npy file of one redshift per mock (default: uniform)")
    p.add_argument("--prior", choices=("baseline", "ubersed", "ubersed_pop"), default="baseline")
    p.add_argument(
        "--bank",
        type=Path,
        help="resolution matrix bank, needed by --prior ubersed and ubersed_pop",
    )
    p.add_argument("--ssp-cache", type=Path, help="saved SSP slots of this FSPS build to load")
    args = p.parse_args()
    if (args.prior != "baseline") != (args.bank is not None):
        raise SystemExit("--bank goes with --prior ubersed or ubersed_pop, and only with them")
    if args.out.exists() and not args.force:
        raise SystemExit(f"refusing to overwrite {args.out}; pass --force if you mean it")
    z = None if args.z is None else np.load(args.z)
    write_mock_seds(
        args.out,
        args.sample_size,
        args.seed,
        args.workers,
        args.chunk_size,
        z,
        bank_file=args.bank,
        ssp_cache=args.ssp_cache,
        pop_ew=args.prior == "ubersed_pop",
    )
