"""Find every Gaia DR4 source within the fibre radius of each scored DESI galaxy.

The radius is 0.75 arcsec, the DESI fibre radius (Myers et al. 2023). Only a row number and a
position are uploaded. sample.py reads the output.
COMMAND: ``uv run python experiments/2026-12-12_factorized_outlier_flows/gaia_xmatch.py``.
"""

import time

import numpy as np
from astropy.io import fits
from astropy.table import Table, vstack
from astroquery.gaia import Gaia

from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-12-12_factorized_outlier_flows"
COLS = (
    "parallax, parallax_error, pmra, pmra_error, pmdec, pmdec_error, parallax_pmra_corr, "
    "parallax_pmdec_corr, pmra_pmdec_corr, tentative_parallax_bias, astrometric_gof_al"
)
# The Gaia position goes in the circle, so the archive can use its index.
QUERY = (
    f"SELECT up.k, {', '.join('g.' + c for c in COLS.split(', '))} FROM tap_upload.up AS up "
    "JOIN gaiadr4.gaia_source AS g ON 1 = CONTAINS(POINT(up.ra, up.dec), "
    f"CIRCLE(g.ra, g.dec, {0.75 / 3600}))"
)

tid = np.load(OUT / "latents.npz")["desi_tid"]
with fits.open(PATHS["DATA"] / "desi_dr1" / "zpix-sv3-bright.fits", memmap=True) as h:
    d = h["ZCATALOG"].data
    d = d[d["ZCAT_PRIMARY"] & np.isin(d["TARGETID"], tid)]
pos = Table({"k": np.arange(len(d)), "ra": d["TARGET_RA"], "dec": d["TARGET_DEC"]})

parts = []
for i in range(0, len(pos), 5000):  # async, since astroquery caps sync jobs at 2000 rows
    job = Gaia.launch_job_async(QUERY, upload_resource=pos[i : i + 5000], upload_table_name="up")
    parts.append(job.get_results())
    time.sleep(5)
g = vstack(parts)
g["TARGETID"] = np.asarray(d["TARGETID"])[g["k"]]
g.remove_column("k")
g.write(OUT / "gaia_dr4.fits", overwrite=True)
print(
    f"{len(g)} Gaia DR4 sources within 0.75 arcsec of {len(np.unique(g['TARGETID']))} of {len(d)}"
)
