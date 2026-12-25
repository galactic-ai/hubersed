"""Measure broad Halpha, star light at z = 0 and the false 8,150 Angstrom bump in all outliers.

QUESTION: which baseline outliers need another tag than their rule or prefilled one?
INPUTS: classes.ecsv, DESI DR1 spectra from SPARCL, without the sky mask of our own files.
COMMAND: ``uv run --with sparclclient python experiments/2026-12-23_outlier_analysis/tag_checks.py``.
RESULT: broad Halpha (gain > 100, sigma > 1,200 km/s, EW > 15 A) gives 14 new AGN after the pages
    were looked at. Star lines above 6 sigma give 4 new blends. The false bump is in 3 outliers.
Assumptions: a broad line in the telluric A band or in a bad spectrum is not counted. The continuum
    under Halpha is straight, so molecular bands of old stars can look broad. The star test sums the
    absorption at the z = 0 Ca, Mg and Ca II lines and compares it with other shifts.
Table tag_checks.ecsv.
"""

from multiprocessing import Pool
from time import sleep

import numpy as np
from astropy.table import Table
from scipy.ndimage import median_filter
from scipy.optimize import least_squares
from sparcl.client import SparclClient

from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-12-23_outlier_analysis"
C = 299792.458
LINES = np.array([6564.61, 6549.86, 6585.27, 6718.29, 6732.67])
STAR = np.array([3934.8, 3969.6, 4227.9, 5168.8, 5174.1, 5185.0, 8500.4, 8544.4, 8664.5])


def halpha(p, x, broad):
    """Return a straight continuum, five narrow lines and, if asked, one broad Halpha."""
    a, b, v, s, ha, n2, s1, s2 = p[:8]
    amps = (ha, n2 / 3, n2, s1, s2)
    y = a + b * (x - 6590) / 100
    for line, amp in zip(LINES, amps, strict=True):
        y = y + amp * np.exp(-0.5 * (((x / line - 1) * C - v) / s) ** 2)
    if broad:
        y = y + p[8] * np.exp(-0.5 * (((x / LINES[0] - 1) * C - p[9]) / p[10]) ** 2)
    return y


def broad_halpha(x, f, iv):
    """Return the chi2 gain, width in km/s and equivalent width in Angstrom of a broad Halpha."""
    k = (x > 6380) & (x < 6800) & (iv > 0)
    if k.sum() < 250:
        return np.nan, np.nan, np.nan
    x, f, e = x[k], f[k], iv[k] ** 0.5
    top, level = np.percentile(f, 99) - np.median(f), np.median(f)
    start, big = [level, 0, 0, 120, top, top / 2, top / 5, top / 5], 1e4
    low, high = [-big, -big, -600, 40, 0, 0, 0, 0], [big, big, 600, 450, big, big, big, big]
    fit = least_squares(lambda p: (halpha(p, x, False) - f) * e, start, bounds=(low, high))
    best = None
    for s in (900, 1800, 3500):
        p0 = [*np.clip(fit.x, np.array(low) + 1e-6, np.array(high) - 1e-6), top / 10, 0, s]
        limits = ([*low, 0, -1500, 600], [*high, big, 1500, 6000])
        r = least_squares(lambda p: (halpha(p, x, True) - f) * e, p0, bounds=limits)
        best = r if best is None or r.cost < best.cost else best
    a, s = best.x[8], best.x[10]
    return 2 * (fit.cost - best.cost), s, a * s / C * LINES[0] * np.sqrt(2 * np.pi) / best.x[0]


def star_lines(w, f, iv):
    """Return the absorption at the z = 0 stellar lines in units of its scatter at other shifts."""
    good = iv > 0
    level = median_filter(np.where(good, f, np.median(f[good])), 151)
    depth, weight = (level - f) * good, iv * good
    shifts = np.r_[0, np.arange(1500, 9000, 150), -np.arange(1500, 9000, 150)]
    out = []
    for v in shifts:
        near = np.min(abs(w[:, None] / (STAR * (1 + v / C)) - 1) * C, axis=1) < 200
        out.append((depth * weight)[near].sum() / np.sqrt(weight[near].sum()))
    return (out[0] - np.median(out[1:])) / (1.4826 * np.median(abs(out[1:] - np.median(out[1:]))))


def bump(w, f, iv):
    """Return the median flux at 8,000-8,300 Angstrom over that of the two sides."""
    mid, left, right = (
        np.median(f[(w > a) & (w < b) & (iv > 0)])
        for a, b in ((8000, 8300), (7350, 7550), (8700, 9000))
    )
    return 2 * mid / (left + right)


def download(ids):
    """Download the DR1 spectra of a few outliers, with a few tries."""
    want = {"targetid": ids, "data_release": ["DESI-DR1"]}
    for wait in (10, 30, 60, None):
        try:
            client = SparclClient()
            found = client.find(outfields=["sparcl_id"], constraints=want, limit=1000).ids
            fields = ["targetid", "survey", "program", "wavelength", "flux", "ivar"]
            return client.retrieve(found, include=fields, dataset_list=["DESI-DR1"]).records
        except Exception as error:
            if wait is None:
                raise RuntimeError(str(error)[:200]) from None
            sleep(wait)


def measure(redshifts):
    """Return the measurements of a few outliers from their TARGETIDs and redshifts."""
    rows = []
    for r in download(list(redshifts)):
        if (r.survey, r.program) == ("sv3", "bright"):
            w, f, iv = (np.array(x, float) for x in (r.wavelength, r.flux, r.ivar))
            broad = broad_halpha(w / (1 + redshifts[r.targetid]), f, iv)
            rows.append((r.targetid, *broad, star_lines(w, f, iv), bump(w, f, iv)))
    return rows


if __name__ == "__main__":
    c = Table.read(OUT / "classes.ecsv")
    c = c[c["baseline"].filled("") != ""]
    c = list(zip(c["TARGETID"].tolist(), c["Z"].tolist(), strict=True))
    with Pool(3) as pool:
        rows = sum(pool.imap(measure, [dict(c[k : k + 40]) for k in range(0, len(c), 40)]), [])
    names = ["target_id", "gain", "sigma", "ew_broad", "star", "bump"]
    t = Table(rows=rows, names=names)
    assert len(set(t["target_id"])) == len(t) == len(c)
    for n in names[1:]:
        t[n] = np.round(t[n], 2)
    t.write(OUT / "tag_checks.ecsv", overwrite=True)
