"""Gaia DR3 sources within 5 arcsec of each outlier of sample.py, as the 2026-11-24 census.

One upload join on the ESA Gaia archive; which sources are stars is decided in seed.py.
INPUTS: sample.tsv here, data/fastspecfit_v4.0/fastspec-iron-sv3-bright.fits for positions.
COMMAND: ``uv run python experiments/2026-12-13_both_pairs_census/fetch_gaia.py``.
OUTPUT: results/2026-12-13_both_pairs_census/gaia5.fits.
RESULT: 2026-12-13. 1,226 Gaia sources within 5 arcsec of 1,104 of the 3,899 targets.
"""

from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table, join
from astroquery.gaia import Gaia

from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / Path(__file__).resolve().parent.name
GAIA_RADIUS = 5.0  # arcsec, as the census
COLS = "source_id, ra, dec, phot_g_mean_mag, parallax, parallax_error, pmra, pmdec, ruwe"

tids = Table.read(OUT / "sample.tsv", format="ascii.tab")["target_id",]
meta = Table.read(PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits",
                  hdu="METADATA")["TARGETID", "RA", "DEC"]  # fmt: skip
pos = join(tids, meta, keys_left="target_id", keys_right="TARGETID")
assert len(pos) == len(tids)
up = Table({"k": np.arange(len(pos)), "ra": pos["RA"], "dec": pos["DEC"]})
query = (
    f"SELECT up.k, {', '.join('g.' + c for c in COLS.split(', '))} FROM tap_upload.up AS up "
    "JOIN gaiadr3.gaia_source AS g ON 1 = CONTAINS(POINT(up.ra, up.dec), "
    f"CIRCLE(g.ra, g.dec, {GAIA_RADIUS / 3600}))"
)
g = Gaia.launch_job_async(query, upload_resource=up, upload_table_name="up").get_results()
g["tid"] = np.asarray(pos["target_id"], np.int64)[g["k"]]
t = SkyCoord(up["ra"][g["k"]], up["dec"][g["k"]], unit="deg")
g["sep"] = t.separation(SkyCoord(g["ra"], g["dec"], unit="deg")).to(u.arcsec).value
g.remove_column("k")
g.write(OUT / "gaia5.fits", overwrite=True)
print(f"{len(pos)} targets; {len(g)} Gaia sources for {len(set(g['tid']))} targets")
