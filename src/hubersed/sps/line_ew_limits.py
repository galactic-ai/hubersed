"""Upper limits W of the rest-frame EW priors of the broad line columns, from FastSpecFit.

W of a column is the 99.99th percentile of its summed FastSpecFit EW in the parent sample.
``scripts/make_line_ew_limits.py`` writes them to ``ION_LIMITS``.
"""

from pathlib import Path

import numpy as np
from astropy.io import fits

ION_LIMITS = Path(__file__).with_name("ion_limits.json")
QUANTILE = 99.99
# Each broad column: its FastSpecFit lines. A forbidden broad column takes the W of its ion's
# narrow lines.
FSF_COLUMNS = {
    "H broad": ("HALPHA_BROAD", "HBETA_BROAD"),
    "[OII] broad": ("OII_3726", "OII_3729"),
    "[OIII] broad": ("OIII_4959", "OIII_5007"),
    "[NII] broad": ("NII_6548", "NII_6584"),
}


def ion_ew_limits(fastspec, parent):
    """Return W per broad line column from a FastSpecFit catalogue.

    Parameters
    ----------
    fastspec : str or Path
        FastSpecFit catalogue with METADATA and FASTSPEC extensions.
    parent : array_like of int
        TARGETIDs of the parent sample.

    Returns
    -------
    dict
        Column name to W in Angstrom. A galaxy's EW of an ion is the sum of its lines' EWs, a line
        with EW <= 0 or zero inverse variance counting zero; only parent galaxies enter.
    """
    with fits.open(fastspec, memmap=True) as h:
        meta, fs = h["METADATA"].data, h["FASTSPEC"].data
        gal = meta["SPECTYPE"] == "GALAXY"
        tid = np.asarray(meta["TARGETID"])[gal]
        assert np.unique(tid).size == tid.size, "repeated TARGETID in FastSpecFit"
        good = np.isin(tid, parent)
        ew = {}
        for line in sum(FSF_COLUMNS.values(), ()):
            e = np.asarray(fs[f"{line}_EW"])[gal]
            ok = good & (e > 0) & (np.asarray(fs[f"{line}_EW_IVAR"])[gal] > 0)
            ew[line] = np.where(ok, e, np.nan)

    limits = {}

    for column, members in FSF_COLUMNS.items():
        total = sum(np.nan_to_num(ew[m]) for m in members)
        seen = np.any([np.isfinite(ew[m]) for m in members], axis=0)
        e = np.where(seen & (total > 0), total, np.nan)
        limits[column] = float(np.nanpercentile(e, QUANTILE))

    return limits
