"""Read one spectrum of a public DESI DR1 coadd, with its resolution matrix."""

from types import SimpleNamespace

import numpy as np
from astropy.io import fits

from hubersed.sps.lsf import DESI_WAV, merged_resolution

URL = "https://data.desi.lbl.gov/public/dr1/spectro/redux/iron/healpix"


def read_coadd(targetid, survey, program, healpix):
    """Read one spectrum and merge its arms by inverse variance.

    Only the rows of this target are downloaded.

    Parameters
    ----------
    targetid : int
        DESI TARGETID.
    survey, program : str
        Survey and program of the coadd, for example "sv3" and "bright".
    healpix : int
        HEALPix pixel of the coadd file.

    Returns
    -------
    dict
        ``wave`` in Angstrom (``DESI_WAV``), ``flux`` in 1e-17 erg/s/cm2/A and its ``ivar``, the
        resolution matrix ``res``, the redrock redshift ``z`` and the Milky Way ``ebv``. The sky
        lines are not masked.
    """
    folder = f"{URL}/{survey}/{program}/{healpix // 100}/{healpix}"
    with fits.open(f"{folder}/redrock-{survey}-{program}-{healpix}.fits", use_fsspec=True) as hdul:
        best = hdul["REDSHIFTS"].data
        z = float(best["Z"][best["TARGETID"] == targetid].item())
    with fits.open(f"{folder}/coadd-{survey}-{program}-{healpix}.fits", use_fsspec=True) as hdul:
        fibermap = hdul["FIBERMAP"].data
        (row,) = np.flatnonzero(fibermap["TARGETID"] == targetid)
        arms = {f"{b}_WAVELENGTH": hdul[f"{b}_WAVELENGTH"] for b in "BRZ"}
        for key in (f"{b}_{ext}" for b in "BRZ" for ext in ("RESOLUTION", "IVAR", "FLUX")):
            arms[key] = SimpleNamespace(data=hdul[key].section)  # indexing reads one row
        res, ebv = merged_resolution(arms, row), float(fibermap["EBV"][row])
        flux, ivar = np.zeros((2, DESI_WAV.size))
        for b in "BRZ":
            first = np.argmin(np.abs(DESI_WAV - arms[f"{b}_WAVELENGTH"].data[0]))
            arm_ivar = np.asarray(arms[f"{b}_IVAR"].data[row], float)
            cols = first + np.arange(arm_ivar.size)
            flux[cols] += arm_ivar * arms[f"{b}_FLUX"].data[row]
            ivar[cols] += arm_ivar
    flux = np.divide(flux, ivar, out=np.zeros_like(flux), where=ivar > 0)
    return dict(wave=DESI_WAV, res=res, flux=flux, ivar=ivar, ebv=ebv, z=z)
