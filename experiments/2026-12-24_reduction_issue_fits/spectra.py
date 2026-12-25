"""Save the faulty SV3 spectrum and a good DR1 repeat of three galaxies for fit.py.

COMMAND: ``uv run python experiments/2026-12-24_reduction_issue_fits/spectra.py``.
OUTPUT: results/2026-12-24_reduction_issue_fits/<TARGETID>_{sv3,repeat}/spectrum.npz.
"""

import numpy as np
from dr1 import read_coadd

from hubersed.io.desi import load_spectrum
from hubersed.paths import PATHS

# TARGETID: healpix, survey and program of the repeat
TARGETS = {
    39627782342312465: (25956, "main", "bright"),
    39633404962014079: (11228, "main", "bright"),
    39633443801270453: (15358, "sv3", "dark"),
}

for tid, (healpix, *repeat) in TARGETS.items():
    s = load_spectrum(tid)
    for name, program in (("sv3", ("sv3", "bright")), ("repeat", repeat)):
        d = read_coadd(tid, *program, healpix)
        if name == "sv3":  # the merge must give the spectrum of the outlier test
            np.testing.assert_allclose(d["flux"][~s.mask], s.flux.value[~s.mask], 1e-3, 1e-3)
            np.testing.assert_allclose(d["z"], s.redshift.value, atol=1e-6)
        out = PATHS["RESULTS"] / "2026-12-24_reduction_issue_fits" / f"{tid}_{name}"
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "spectrum.npz", **d)
