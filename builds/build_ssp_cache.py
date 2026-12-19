"""Build every SSP slot of the installed FSPS, save them, and check the file in a new process.

The check loads the file and must give the same spectrum, bit for bit, as the built slots.
COMMAND: ``python builds/build_ssp_cache.py <cache.npz> --processes <n>``, on a compute node
through build_ssp_cache.slurm.
OUTPUT: <cache.npz>, read by ``hubersed.sps.ssp_cache.load_ssp_cache``.
"""

import argparse
import multiprocessing
from pathlib import Path

import fsps
import numpy as np

from hubersed.sps.ssp_cache import load_ssp_cache, save_ssp_cache


def loaded_spectrum(path):
    """Return the spectrum of a 1 Gyr population that takes its slots from ``path``."""
    sp = fsps.StellarPopulation(zcontinuous=1)
    load_ssp_cache(sp, path)
    return sp.get_spectrum(tage=1.0)[1]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("path", type=Path)
    p.add_argument("--processes", type=int, default=1, help="slots built at once")
    args = p.parse_args()
    sp = fsps.StellarPopulation(zcontinuous=1)
    sp.build_ssps(processes=args.processes)
    save_ssp_cache(sp, args.path)
    built = sp.get_spectrum(tage=1.0)[1]
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        loaded = pool.apply(loaded_spectrum, (args.path,))
    if not np.array_equal(built, loaded):
        raise SystemExit(f"the spectrum from {args.path} differs from the built one")
    print(f"saved {args.path}, and its spectrum is identical to the built one")
