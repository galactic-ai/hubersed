"""Raw-spectrum rest-frame emission-line EWs in Westfall et al. (2019) bands."""

import numpy as np

BANDS = {
    "oii": ((3716.3, 3738.3), (3696.3, 3716.3), (3738.3, 3758.3)),
    "hb": ((4852.7, 4872.7), (4798.9, 4838.9), (4885.6, 4925.6)),
    "oiii": ((4998.2, 5018.2), (4978.2, 4998.2), (5018.2, 5038.2)),
    "ha": ((6557.6, 6571.6), (6483.0, 6513.0), (6623.0, 6653.0)),
    "nii": ((6575.3, 6595.3), (6483.0, 6513.0), (6623.0, 6653.0)),
    "sii": ((6711.3, 6739.7), (6673.0, 6703.0), (6748.0, 6778.0)),
}
MIN_GOOD = 0.25


def ew_batch(rest, flam, good, bands, err=None):
    """Return the EWs (and errors if ``err`` is given) for one line of (n, npix) spectra."""
    (m0, m1), (b0, b1), (r0, r1) = bands
    inb = [(rest >= lo) & (rest <= hi) for lo, hi in bands]
    ok = np.ones(rest.shape[0], bool)
    for s in inb:
        n_all = s.sum(1)
        ok &= (n_all > 0) & ((s & good).sum(1) >= MIN_GOOD * np.maximum(n_all, 1))
    side = []
    for s in inb[1:]:
        x = np.where(s & good, flam, np.nan)
        side.append(np.nanmedian(x, axis=1) if x.size else np.full(rest.shape[0], np.nan))
    cb, cr = side
    xb, xr = (b0 + b1) / 2, (r0 + r1) / 2
    cont = cb[:, None] + (cr - cb)[:, None] * (rest - xb) / (xr - xb)
    m = inb[0] & good
    nm = m.sum(1)
    with np.errstate(all="ignore"):
        ew = (m1 - m0) * np.where(m, (flam - cont) / cont, 0).sum(1) / nm
        ew = np.where(ok & (nm > 0), ew, np.nan)
        if err is None:
            return ew
        cmain = np.where(m, cont, np.nan)
        cbar = np.nanmean(cmain, axis=1)
        var_line = np.where(m, err**2, 0).sum(1) / nm**2 / cbar**2
        var_side = []
        for s in inb[1:]:
            ns = (s & good).sum(1)
            sig = np.sqrt(np.nanmean(np.where(s & good, err**2, np.nan), axis=1))
            var_side.append((1.253 * sig) ** 2 / np.maximum(ns, 1))
        flux_ratio = np.nanmean(np.where(m, flam, np.nan), axis=1) / cbar
        var_cont = flux_ratio**2 * 0.25 * (var_side[0] + var_side[1]) / cbar**2
        sig_ew = (m1 - m0) * np.sqrt(var_line + var_cont)
        return ew, np.where(np.isfinite(ew), sig_ew, np.nan)
