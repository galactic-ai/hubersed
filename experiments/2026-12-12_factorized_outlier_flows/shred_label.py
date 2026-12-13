"""Label scored DESI targets that sit on a shredded part of a brighter galaxy, from FRACFLUX.

FRACFLUX is the profile-weighted flux from other sources over the total flux (Legacy Surveys DR9).
Two published rules: FRACFLUX <= 0.35 in any two bands keeps a source (LOW-Z, Darragh-Ford et al.
2023, from SAGA), and FRACFLUX <= 0.25 in g, r and z (Pucha et al. 2025). A label only, since the
outlier test uses spectra. FRACFLUX comes from the Data Lab table ls_dr9.tractor by ls_id.
COMMAND: ``uv run python experiments/2026-12-12_factorized_outlier_flows/shred_label.py``.
"""

import numpy as np
from astropy.io import fits
from astropy.table import Table, join, vstack
from astroquery.utils.tap.core import TapPlus

from hubersed.detect.sky_screens import DL_TAP, query
from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-12-12_factorized_outlier_flows"
pv = np.load(OUT / "pvalues.npz")
with fits.open(PATHS["DATA"] / "desi_dr1" / "zpix-sv3-bright.fits", memmap=True) as h:
    d = h["ZCATALOG"].data
    d = d[d["ZCAT_PRIMARY"] & np.isin(d["TARGETID"], pv["target_id"])]
    ids = Table(
        {
            c: np.asarray(d[c]).astype(np.int64)
            for c in ("TARGETID", "RELEASE", "BRICKID", "BRICK_OBJID")
        }
    )
ids["ls_id"] = (ids["RELEASE"] << 40) | (ids["BRICKID"] << 16) | ids["BRICK_OBJID"]

tap = TapPlus(url=DL_TAP, verbose=False)
cols = "ls_id, release, brickid, objid, fracflux_g, fracflux_r, fracflux_z"
parts = []
for i in range(0, len(ids), 1000):
    q = f"SELECT {cols} FROM ls_dr9.tractor WHERE ls_id IN ({', '.join(map(str, ids['ls_id'][i : i + 1000]))})"
    parts.append(query(lambda q=q: tap.launch_job(q).get_results()))
g = join(ids, vstack(parts), keys="ls_id")
# The ls_id packing is checked against the IDs the archive returns.
assert (g["RELEASE"] == g["release"]).all() and (g["BRICKID"] == g["brickid"]).all()
assert (g["BRICK_OBJID"] == g["objid"]).all()

ff = np.stack([np.asarray(g[f"fracflux_{b}"], float) for b in "grz"], 1)
g["shred_lowz"] = (ff <= 0.35).sum(1) < 2
g["shred_pucha"] = ~(ff <= 0.25).all(1)
g["TARGETID", "fracflux_g", "fracflux_r", "fracflux_z", "shred_lowz", "shred_pucha"].write(
    OUT / "shred.fits", overwrite=True
)
rare = np.isin(g["TARGETID"], pv["target_id"][pv["u"] <= 1e-3])
print(
    f"{len(g)} of {len(ids)} matched, {(~np.isfinite(ff)).any(1).sum()} with a missing band. Shreds, "
    f"LOW-Z rule: {g['shred_lowz'].sum()} ({(g['shred_lowz'] & rare).sum()} of {rare.sum()} with "
    f"u <= 1e-3); Pucha rule: {g['shred_pucha'].sum()} ({(g['shred_pucha'] & rare).sum()})"
)
