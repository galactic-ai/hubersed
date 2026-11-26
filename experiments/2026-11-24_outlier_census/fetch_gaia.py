"""Gaia DR3 sources within 5 arcsec of the census outliers that the 2026-11-10 Gaia table missed.

These are the v4.0 entrants, marked ``not covered`` in sample.tsv. The query is the one of
experiments/2026-11-10_data_quality_screen/fetch.py, on the ESA Gaia archive.
INPUTS: results/2026-11-24_outlier_census/sample.tsv (sample.py),
data/fastspecfit_v4.0/fastspec-iron-sv3-bright.fits for positions.
COMMAND: ``uv run python experiments/2026-11-24_outlier_census/fetch_gaia.py``.
OUTPUT: results/2026-11-24_outlier_census/gaia5_entrants.fits.
RESULT: 2026-11-24. 12 Gaia sources within 5 arcsec of 10 of the 17 targets. Which are stars is
decided in seed.py.
"""

import warnings

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table, vstack
from astroquery.gaia import Gaia

from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-11-24_outlier_census"
GAIA_RADIUS = 5.0  # arcsec
COLS = "source_id, ra, dec, phot_g_mean_mag, parallax, parallax_error, pmra, pmdec, ruwe"


def main():
    """Query Gaia around each uncovered target and write the matches."""
    warnings.filterwarnings("ignore")
    df = pd.read_csv(OUT / "sample.tsv", sep="\t")
    tids = df.loc[df["screen_1110"] == "not covered", "target_id"].to_numpy(np.int64)
    with fits.open(PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits") as h:
        meta = h["METADATA"].data
        row = {int(t): i for i, t in enumerate(meta["TARGETID"])}
        ra = np.array([float(meta["RA"][row[t]]) for t in tids])
        dec = np.array([float(meta["DEC"][row[t]]) for t in tids])
    parts = []
    for k in range(0, len(tids), 50):
        cones = " OR ".join(
            f"1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {r:.7f}, {d:.7f}, "
            f"{GAIA_RADIUS / 3600:.7f}))"
            for r, d in zip(ra[k : k + 50], dec[k : k + 50], strict=True)
        )
        g = Gaia.launch_job_async(
            f"SELECT {COLS} FROM gaiadr3.gaia_source WHERE {cones}"
        ).get_results()
        if len(g) == 0:
            continue
        sc_t = SkyCoord(ra[k : k + 50], dec[k : k + 50], unit="deg")
        sc_g = SkyCoord(np.asarray(g["ra"], float), np.asarray(g["dec"], float), unit="deg")
        it, ig, sep, _ = sc_g.search_around_sky(sc_t, GAIA_RADIUS * u.arcsec)
        m = g[ig]
        m["tid"] = tids[k : k + 50][it]
        m["sep"] = sep.arcsec
        parts.append(m)
    gj = vstack(parts) if parts else Table(names=[*COLS.split(", "), "tid", "sep"])
    gj.write(OUT / "gaia5_entrants.fits", overwrite=True)
    print(
        f"{len(tids)} targets; Gaia sources within {GAIA_RADIUS}'': {len(gj)} "
        f"for {np.unique(np.asarray(gj['tid'])).size} targets"
    )


if __name__ == "__main__":
    main()
