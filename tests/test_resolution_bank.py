"""The arm merge of the resolution matrix bank."""

import numpy as np
from astropy.io import fits


def coadd(wave, arms):
    """Return an HDUList with one target row per arm, each arm given as (start, ivar, R)."""
    hdus = [fits.PrimaryHDU()]
    for b, (start, ivar, r) in arms.items():
        hdus += [
            fits.ImageHDU(wave[start : start + ivar.size], name=f"{b}_WAVELENGTH"),
            fits.ImageHDU(ivar[None], name=f"{b}_IVAR"),
            fits.ImageHDU(r[None], name=f"{b}_RESOLUTION"),
        ]
    return fits.HDUList(hdus)


def test_merge_weights_the_overlap_by_ivar():
    """In the overlap R is the ivar-weighted mean of the arms; with no ivar it stays zero."""
    from hubersed.sps.lsf import merged_resolution

    wave = 3600.0 + 0.8 * np.arange(12)
    ones = np.ones(6)
    arms = {
        "B": (0, np.r_[ones[:5], 0.0], np.full((3, 6), 1.0)),
        "R": (4, 3 * ones, np.full((3, 6), 2.0)),
        "Z": (10, np.zeros(2), np.full((3, 2), 5.0)),
    }
    m = merged_resolution(coadd(wave, arms), 0, wave)
    assert np.allclose(m[:, :4], 1.0)
    assert np.allclose(m[:, 4], (1 * 1 + 3 * 2) / 4)  # both arms
    assert np.allclose(m[:, 5:10], 2.0)  # B has ivar 0 at 5
    assert not m[:, 10:].any()
