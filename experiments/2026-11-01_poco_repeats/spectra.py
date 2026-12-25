"""Save the DR1 sv3 bright spectrum of 39633451376184624 and its sv3 dark repeat for fit.py.

COMMAND: ``uv run python experiments/2026-11-01_poco_repeats/spectra.py``.
OUTPUT: results/2026-11-01_poco_repeats/39633451376184624/{sv3,repeat}/spectrum.npz.
"""

import numpy as np
from dr1 import read_coadd

from hubersed.io.desi import load_spectrum
from hubersed.paths import PATHS

TID, HEALPIX = 39633451376184624, 15359

s = load_spectrum(TID)
for name, program in (("sv3", "bright"), ("repeat", "dark")):
    d = read_coadd(TID, "sv3", program, HEALPIX)
    if name == "sv3":  # the merge must give the spectrum of the outlier test
        np.testing.assert_allclose(d["flux"][~s.mask], s.flux.value[~s.mask], 1e-3, 1e-3)
        np.testing.assert_allclose(d["z"], s.redshift.value, atol=1e-6)
    out = PATHS["RESULTS"] / "2026-11-01_poco_repeats" / str(TID) / name
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "spectrum.npz", **d)
