"""Catalogued stellar-population values of the continuum candidates, for the case-study text.

QUESTION: what do FastSpecFit v4.0, CIGALE v1.2 and Li+26 (arXiv:2607.19162) give for 256
(39633332836764152) and 086 (39627836721463943)?
HYPOTHESIS: none; a lookup.
INPUTS: data/fastspecfit_v4.0/fastspec-iron-sv3-bright.fits (SPECPHOT); data/cigale_dr1/
IronPhysProp_v1.2.fits; data/LI26_VAC/BGS_catalog.fits (FIT_RES, ZCAT; M in Msun, ages in log yr,
metallicities as Z, per the Li+26 data model, draft.tex appendix app:data_model).
SEED: none.
COMMAND: ``uv run --no-sync python experiments/2026-11-25_case2_caveats/catalogs.py``.
RESULT: 2026-11-25. 256: FastSpecFit LOGMSTAR 10.993, CIGALE LOGM 11.189 +- 0.080, Li+26 log M 10.995
(mass-weighted age 9.91 Gyr, sigma 211.6 km/s). 086: FastSpecFit 11.189, CIGALE 11.279 +- 0.087, Li+26
10.958 (SV3) and 10.875 (main). FastSpecFit ZZSUN and TAUV read 0.000 for 256 and are not used.
FIGURES: results/2026-11-25_case2_caveats/catalogs.txt.
"""

import numpy as np
from astropy.io import fits

from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-11-25_case2_caveats"
TIDS = {"256": 39633332836764152, "086": 39627836721463943}
lines = []


def say(s=""):
    """Print ``s`` and keep it for catalogs.txt."""
    print(s)
    lines.append(s)


with fits.open(
    PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits", memmap=True
) as h:
    fs = h["SPECPHOT"].data
    fs_tid = np.asarray(fs["TARGETID"], np.int64)
    for name, tid in TIDS.items():
        i = int(np.flatnonzero(fs_tid == tid)[0])
        say(f"{name} FastSpecFit v4.0 (SV3 bright): LOGMSTAR {fs['LOGMSTAR'][i]:.3f}, AGE "
            f"{fs['AGE'][i]:.2f} Gyr, ZZSUN {fs['ZZSUN'][i]:.3f}, VDISP {fs['VDISP'][i]:.1f} km/s, "
            f"TAUV {fs['TAUV'][i]:.3f}")  # fmt: skip
with fits.open(PATHS["DATA"] / "cigale_dr1" / "IronPhysProp_v1.2.fits", memmap=True) as h:
    cg = h[1].data
    for name, tid in TIDS.items():
        for j in np.flatnonzero((cg["TARGETID"] == tid) & (cg["PROGRAM"] == "bright")):
            say(f"{name} CIGALE v1.2 ({cg['SURVEY'][j]} bright): LOGM {cg['LOGM'][j]:.3f} +- "
                f"{cg['LOGM_ERR'][j]:.3f}, LOGSFR {cg['LOGSFR'][j]:.2f} +- {cg['LOGSFR_ERR'][j]:.2f}")  # fmt: skip
with fits.open(PATHS["DATA"] / "LI26_VAC" / "BGS_catalog.fits", memmap=True) as h:
    zc, fr = h["ZCAT"].data, h["FIT_RES"].data

    def first(col, j):
        """Return the first element of a FIT_RES cell (some cells are arrays)."""
        return float(np.ravel(fr[col][j])[0])

    for name, tid in TIDS.items():
        for j in np.flatnonzero(zc["TARGETID"] == tid):
            say(f"{name} Li+26 ({zc['SURVEY'][j]} {zc['PROGRAM'][j]}): log M {np.log10(first('M', j)):.3f} "
                f"(M in Msun; fibre or total not stated in the data model), mass-weighted age "
                f"{10 ** first('age_M', j) / 1e9:.2f} Gyr, Z_M {first('z_M', j):.4f}, sigma {first('vd', j):.1f} km/s, "
                f"Dn4000 {first('D4000_n', j):.3f}")  # fmt: skip
(OUT / "catalogs.txt").write_text("\n".join(lines) + "\n")
