"""Save the DR1 spectrum and resolution matrix of 39633332836764152, merged and per arm.

fit.py reads the merged matrix, and the recoadd (recoadd.slurm) also the arms.

COMMAND: ``uv run --no-sync python experiments/2026-11-01_poco_repeats/resolution_matrix.py
<coadd-sv3-bright-10157.fits>``.
OUTPUT: results/2026-11-01_poco_repeats/39633332836764152/resolution_matrix.npz.
"""

import sys

import numpy as np
from astropy.io import fits

from hubersed.io.desi import load_spectrum
from hubersed.paths import PATHS
from hubersed.sps.lsf import DESI_WAV, merged_resolution

TID = 39633332836764152
OUT = PATHS["RESULTS"] / "2026-11-01_poco_repeats" / str(TID)

with fits.open(sys.argv[1], memmap=True) as hdul:
    (row,) = np.flatnonzero(hdul["FIBERMAP"].data["TARGETID"] == TID)
    res = merged_resolution(hdul, row)
    arms = {f"{b}_wave": hdul[f"{b}_WAVELENGTH"].data for b in "brz"}
    for key, ext in dict(flux="FLUX", ivar="IVAR", mask="MASK", res="RESOLUTION").items():
        arms |= {f"{b}_{key}": hdul[f"{b}_{ext}"].data[row] for b in "brz"}

s = load_spectrum(TID)
np.savez(
    OUT / "resolution_matrix.npz",
    wave=DESI_WAV,
    res=res,
    flux=s.flux.value,
    ivar=s.uncertainty.array,
    **arms,
)
