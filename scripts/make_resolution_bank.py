"""Write a bank of DR1 coadd resolution matrices of random parent galaxies, for the UberSED mocks.

Run as ``uv run python scripts/make_resolution_bank.py --sample SAMPLE.npz --zpix ZPIX.fits
--coadds DIR -o BANK.npz``. It draws ``-n`` TARGETIDs from the sample and merges each one's R over
the arms (``hubersed.sps.lsf.merged_resolution``). Columns with no data in any arm stay zero, as
in DESI, and ``empty`` marks them so the mocks can mask those pixels. Moved from
experiments/2026-11-09_r_matrix_survey and the rbank step of experiments/2026-11-09_mocks_v2_outliers.
"""

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits

from hubersed.sps.lsf import DESI_WAV, lookup_healpix, merged_resolution

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Write a bank of DR1 coadd resolution matrices.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--sample", type=Path, required=True, help="npz with the parent target_id")
    p.add_argument("--zpix", type=Path, required=True, help="zpix catalogue (TARGETID, HEALPIX)")
    p.add_argument(
        "--coadds", type=Path, required=True, help="folder of <hpx>/coadd-sv3-bright-<hpx>.fits"
    )
    p.add_argument("-n", type=int, default=1000, help="number of targets")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("-o", "--out", type=Path, required=True, help="npz file to write")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    tid = np.sort(rng.choice(np.load(args.sample)["target_id"], args.n, replace=False))
    hpx = lookup_healpix(tid, args.zpix)
    healpix = np.array([hpx[int(t)] for t in tid])
    res = [None] * tid.size
    for h in np.unique(healpix):
        with fits.open(args.coadds / str(h) / f"coadd-sv3-bright-{h}.fits", memmap=True) as hdul:
            fibermap = np.asarray(hdul["FIBERMAP"].data["TARGETID"])
            for i in np.flatnonzero(healpix == h):
                (row,) = np.flatnonzero(fibermap == tid[i])
                res[i] = merged_resolution(hdul, row)
    res = np.stack(res).astype(np.float32)
    empty = ~res.any(axis=1)
    np.savez(args.out, targetid=tid, healpix=healpix, wave=DESI_WAV, res=res, empty=empty)
    print(
        f"{tid.size} targets in {np.unique(healpix).size} healpix; {empty.sum()} empty columns "
        f"in {empty.any(axis=1).sum()} targets"
    )
