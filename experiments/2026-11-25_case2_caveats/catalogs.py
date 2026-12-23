"""Catalogued mass, age and velocity dispersion of the case-2 galaxy.

QUESTION: what do FastSpecFit v4.0, CIGALE v1.2 and Li+26 (arXiv:2607.19162) give for 39633332836764152?
HYPOTHESIS: none, a lookup.
INPUTS: the three catalogues in data/.
SEED: none.
COMMAND: ``uv run --no-sync python experiments/2026-11-25_case2_caveats/catalogs.py``.
RESULT: 2026-12-20. log M 11.333 (FastSpecFit, with Planck18 h), 11.189 +- 0.080 (CIGALE), 10.995 (Li+26).
Assumptions: CIGALE and Li+26 masses stay on their own cosmologies.
FIGURES: none. Table in results/2026-11-25_case2_caveats/catalogs.ecsv.
"""

# %%
from pathlib import Path

import numpy as np
from astropy.cosmology import Planck18
from astropy.io import fits
from astropy.table import Table

from hubersed.paths import PATHS

TID = 39633332836764152
DATA = PATHS["DATA"]
OUT = PATHS["RESULTS"] / Path(__file__).resolve().parent.name

with fits.open(DATA / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits") as hdus:
    phot = hdus["SPECPHOT"].data
    (fast,) = phot[phot["TARGETID"] == TID]
with fits.open(DATA / "cigale_dr1" / "IronPhysProp_v1.2.fits") as hdus:
    (cigale,) = hdus[1].data[hdus[1].data["TARGETID"] == TID]
with fits.open(DATA / "LI26_VAC" / "BGS_catalog.fits") as hdus:
    (li,) = hdus["FIT_RES"].data[hdus["ZCAT"].data["TARGETID"] == TID]

table = Table(names=("catalogue", "log_mass", "error", "age_gyr", "sigma"), dtype=("U16", *"ffff"))
# FastSpecFit uses h = 1 distances
log_mass = fast["LOGMSTAR"] - 2 * np.log10(Planck18.h)
table.add_row(("FastSpecFit v4.0", log_mass, np.nan, fast["AGE"], fast["VDISP"]))
table.add_row(("CIGALE v1.2", cigale["LOGM"], cigale["LOGM_ERR"], np.nan, np.nan))
age = 10 ** (np.ravel(li["age_M"])[0] - 9)
table.add_row(("Li+26", np.log10(np.ravel(li["M"])[0]), np.nan, age, np.ravel(li["vd"])[0]))
table.round(3)
table.pprint_all()
OUT.mkdir(parents=True, exist_ok=True)
table.write(OUT / "catalogs.ecsv", overwrite=True)
