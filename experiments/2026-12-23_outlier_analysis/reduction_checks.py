"""Compare the blue half of every outlier spectrum with its DR1 repeats and its fibre photometry.

QUESTION: which outliers have a wrong SV3 blue end?
INPUTS: classes.ecsv, zpix-sv3-bright.fits (fibre fluxes), DESI DR1 spectra from SPARCL.
COMMAND: ``uv run --with sparclclient python experiments/2026-12-23_outlier_analysis/reduction_checks.py``.
RESULT: 1,738 of 3,922 outliers have a repeat. In 144 the colours differ by a factor of 1.5 or more
    at 4 sigma, and in 103 of them SV3 is further from the photometry.
Assumptions: the colour is the mean flux at 3,700-4,780 A over that at 5,900-7,300 A, divided by the
    g/r fibre flux ratio and by the median of all outliers of similar g/r. The repeat with the
    smallest error is used. Real variability would also count as a difference.
Table reduction_checks.ecsv.
"""

import numpy as np
from astropy.io import fits
from astropy.table import Table, join
from sparcl.client import SparclClient

from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-12-23_outlier_analysis"
FIELDS = ["targetid", "survey", "program", "wavelength", "flux", "ivar"]


def band(r, low, high):
    """Return the mean flux of a band and its error."""
    w, f, iv = (np.array(x, float) for x in (r.wavelength, r.flux, r.ivar))
    k = (w > low) & (w < high) & (iv > 0)
    if k.sum() < 100:
        return np.nan, np.nan
    return f[k].mean(), np.sqrt((1 / iv[k]).sum()) / k.sum()


def measure(client, ids):
    """Return the blue flux and the blue to red ratio of all DR1 spectra of a few outliers."""
    rows = []
    want = {"targetid": ids, "data_release": ["DESI-DR1"]}
    found = client.find(outfields=["sparcl_id"], constraints=want, limit=1000).ids
    for r in client.retrieve(found, include=FIELDS, dataset_list=["DESI-DR1"]).records:
        (blue, eb), (red, er) = band(r, 3700, 4780), band(r, 5900, 7300)
        end, ee = band(r, 3700, 4300)
        ratio, error = blue / red, np.hypot(eb / red, blue * er / red**2)
        rows.append((r.targetid, f"{r.survey} {r.program}", ratio, error, end / ee))
    return rows


if __name__ == "__main__":
    ids = Table.read(OUT / "classes.ecsv")["TARGETID"].tolist()
    client = SparclClient()
    rows = sum((measure(client, ids[k : k + 40]) for k in range(0, len(ids), 40)), [])
    t = Table(rows=rows, names=["target_id", "spectrum", "colour", "error", "blue_end"])
    with fits.open(PATHS["DATA"] / "desi_dr1" / "zpix-sv3-bright.fits", memmap=True) as h:
        d = h[1].data[np.isin(h[1].data["TARGETID"], ids)]
        g_r = Table({"target_id": d["TARGETID"], "g_r": d["FIBERFLUX_G"] / d["FIBERFLUX_R"]})
    t = join(t, g_r)
    bins = np.digitize(t["g_r"], np.nanpercentile(t["g_r"], np.arange(10, 100, 10)))
    typical = np.array([np.nanmedian((t["colour"] / t["g_r"])[bins == b]) for b in range(10)])
    for name in ("colour", "error"):
        t[name] = np.round(t[name] / t["g_r"] / typical[bins], 3)
    t["blue_end"] = np.round(t["blue_end"], 1)
    sv3 = t["spectrum"] == "sv3 bright"
    repeats = t[~sv3 & np.isfinite(t["error"])]
    repeats.sort("error")
    first = np.unique(repeats["target_id"], return_index=True)[1]
    names = ["target_id", "spectrum", "colour", "error", "blue_end"]
    checks = join(
        t[sv3]["target_id", "colour", "error", "blue_end"],
        repeats[first][names],
        keys="target_id",
        join_type="left",
        table_names=["sv3", "repeat"],
    )
    assert len(checks) == len(ids)
    checks.write(OUT / "reduction_checks.ecsv", overwrite=True)
    print(len(checks), "outliers,", len(first), "with a repeat")
