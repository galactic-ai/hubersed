"""Gaia DR3 sources within 5 arcsec of the v2 outliers that the 2026-11-10 Gaia table missed.

The ESA Gaia archive is closed for the DR4 deployment (its page on 2026-11-25: "temporarily
unavailable due to preparations for DR4"), so the cone query of
experiments/2026-11-24_outlier_census/fetch_gaia.py runs on the same table, gaiadr3.gaia_source, at
the ARI Heidelberg TAP mirror. Check first: for 20 targets of the 2026-11-10 ESA table the mirror
must return the same sources with the same values.
INPUTS: results/2026-11-25_v2_outlier_census/sample.tsv (sample.py),
results/2026-11-10_data_quality_screen/gaia5.fits, data/fastspecfit_v4.0/fastspec-iron-sv3-bright.fits
for positions.
COMMAND: ``uv run python experiments/2026-11-25_v2_outlier_census/fetch_gaia.py``.
OUTPUT: results/2026-11-25_v2_outlier_census/gaia5_entrants.fits.
"""

import warnings
from pathlib import Path

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table, vstack
from astroquery.utils.tap.core import TapPlus

from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / Path(__file__).resolve().parent.name
MIRROR = "https://gaia.ari.uni-heidelberg.de/tap"
GAIA_RADIUS = 5.0  # arcsec, as the census
COLS = "source_id, ra, dec, phot_g_mean_mag, parallax, parallax_error, pmra, pmdec, ruwe"
N_CHECK = 20


def positions(tids):
    """Return the FastSpecFit v4.0 RA and Dec of ``tids``."""
    with fits.open(PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits") as h:
        meta = h["METADATA"].data
        row = {int(t): i for i, t in enumerate(meta["TARGETID"])}
        ra = np.array([float(meta["RA"][row[t]]) for t in tids])
        dec = np.array([float(meta["DEC"][row[t]]) for t in tids])
    return ra, dec


def cones(tap, tids):
    """Return the Gaia sources within GAIA_RADIUS of each target, as the census query."""
    ra, dec = positions(tids)
    parts = []
    for k in range(0, len(tids), 50):
        where = " OR ".join(
            f"1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {r:.7f}, {d:.7f}, "
            f"{GAIA_RADIUS / 3600:.7f}))"
            for r, d in zip(ra[k : k + 50], dec[k : k + 50], strict=True)
        )
        g = tap.launch_job(f"SELECT {COLS} FROM gaiadr3.gaia_source WHERE {where}").get_results()
        if len(g) == 0:
            continue
        sc_t = SkyCoord(ra[k : k + 50], dec[k : k + 50], unit="deg")
        sc_g = SkyCoord(np.asarray(g["ra"], float), np.asarray(g["dec"], float), unit="deg")
        it, ig, sep, _ = sc_g.search_around_sky(sc_t, GAIA_RADIUS * u.arcsec)
        m = g[ig]
        m["tid"] = np.asarray(tids)[k : k + 50][it]
        m["sep"] = sep.arcsec
        parts.append(m)
    return vstack(parts) if parts else Table(names=[*COLS.split(", "), "tid", "sep"])


def values(t):
    """Return the query columns of ``t`` by (tid, source_id), masked entries as NaN."""
    cols = COLS.split(", ")[1:]
    out = {}
    for r in t:
        out[(int(r["tid"]), int(r["source_id"]))] = np.array(
            [np.nan if np.ma.is_masked(r[c]) else float(r[c]) for c in cols]
        )
    return out


def main():
    """Check the mirror against the 2026-11-10 ESA table, then query the uncovered targets."""
    warnings.filterwarnings("ignore")
    tap = TapPlus(url=MIRROR)
    esa = Table.read(PATHS["RESULTS"] / "2026-11-10_data_quality_screen" / "gaia5.fits")
    check = sorted({int(t) for t in esa["tid"]})[:N_CHECK]
    want = values(esa[np.isin(np.asarray(esa["tid"], np.int64), check)])
    got = values(cones(tap, np.array(check, np.int64)))
    assert set(got) == set(want), f"sources differ: {set(got) ^ set(want)}"
    for key, v in want.items():
        assert np.allclose(got[key], v, rtol=1e-9, atol=0, equal_nan=True), (key, got[key], v)
    print(f"mirror check: {len(want)} sources of {N_CHECK} targets equal the 2026-11-10 ESA rows")

    df = pd.read_csv(OUT / "sample.tsv", sep="\t")
    tids = df.loc[df["screen_1110"] == "not covered", "target_id"].to_numpy(np.int64)
    gj = cones(tap, tids)
    gj.write(OUT / "gaia5_entrants.fits", overwrite=True)
    print(
        f"{len(tids)} targets; Gaia sources within {GAIA_RADIUS}'': {len(gj)} "
        f"for {np.unique(np.asarray(gj['tid'])).size} targets"
    )


if __name__ == "__main__":
    main()
