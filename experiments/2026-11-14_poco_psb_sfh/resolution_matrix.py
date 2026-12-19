"""Save the DR1 spectrum and resolution matrix of 39633421919584782 for fit.py.

COMMAND: ``uv run --no-sync python experiments/2026-11-14_poco_psb_sfh/resolution_matrix.py
<coadd-sv3-bright-11231.fits>``.
OUTPUT: results/2026-11-14_poco_psb_sfh/39633421919584782/resolution_matrix.npz.
"""

import sys

import numpy as np
from astropy.io import fits

from hubersed.io.desi import load_spectrum
from hubersed.paths import PATHS
from hubersed.sps.lsf import DESI_WAV, merged_resolution

TID = 39633421919584782
OUT = PATHS["RESULTS"] / "2026-11-14_poco_psb_sfh" / str(TID)

with fits.open(sys.argv[1], memmap=True) as hdul:
    (row,) = np.flatnonzero(hdul["FIBERMAP"].data["TARGETID"] == TID)
    res = merged_resolution(hdul, row)

s = load_spectrum(TID)
np.savez(
    OUT / "resolution_matrix.npz",
    wave=DESI_WAV,
    res=res,
    flux=s.flux.value,
    ivar=s.uncertainty.array,
)
