"""DESI line spread function, measured from the per-target resolution matrices."""

from pathlib import Path

import astropy.io.fits as fits
import astropy.table as aTable
import numpy as np
from scipy.sparse import csr_matrix, lil_matrix

# Median DESI resolving power, written by scripts/build_desi_resolution.py and tracked with
# the package.
LSF_CALIBRATION = Path(__file__).with_name("desi_lsf_calibration.npz")

C_KMS = 299792.458
DESI_BASE_URL = "https://data.desi.lbl.gov/public/dr1/spectro/redux/iron/"
DESI_WAV = np.linspace(3600.0, 9824.0, 7781, dtype=np.float64)
ZPIX_FILE = DESI_BASE_URL + "zcatalog/v1/zpix-sv3-bright.fits"


def sample_target_ids(dataset, n_sample=100, seed=42):
    """Return a random sample of TARGETIDs from a spender Parquet dataset.

    Parameters
    ----------
    dataset : str or Path
        Spender Parquet dataset. Only its ``target_id`` column is read.
    n_sample : int
        How many TARGETIDs to return, at most the number in the dataset.
    seed : int
        Seed for ``np.random.default_rng``.

    Returns
    -------
    np.ndarray
        The sampled TARGETIDs.
    """
    import pyarrow.parquet as pq

    files = sorted((Path(dataset) / "data").glob("*.parquet"))
    target_ids = np.concatenate(
        [pq.read_table(f, columns=["target_id"])["target_id"].to_numpy() for f in files]
    )
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(target_ids), min(n_sample, len(target_ids)), replace=False)
    return target_ids[idx]


def lookup_healpix(target_ids, zpix_file=ZPIX_FILE):
    """Find the HEALPix pixel of each TARGETID in the DESI zpix catalog.

    Parameters
    ----------
    target_ids : iterable of int
        TARGETIDs to look up.
    zpix_file : str
        Path or URL of the zpix catalog. The default is the DR1 SV3 bright catalog.

    Returns
    -------
    dict
        HEALPix number keyed by TARGETID. Missing TARGETIDs are left out with a warning.
    """
    zpix = aTable.Table.read(zpix_file)
    zpix_tids = zpix["TARGETID"]
    zpix_hpix = zpix["HEALPIX"]

    tid_to_hpix = {}
    for tid in target_ids:
        match = zpix_tids == tid
        if np.any(match):
            tid_to_hpix[int(tid)] = int(zpix_hpix[match][0])
        else:
            print(f"  Warning: TARGETID {tid} not found in zpix")
    return tid_to_hpix


def coadd_url(hpix, survey="sv3", program="bright"):
    """Return the DR1 URL of the coadd FITS file for one HEALPix pixel."""
    filename = f"coadd-{survey}-{program}-{hpix}.fits"
    return f"{DESI_BASE_URL}/healpix/{survey}/{program}/{str(hpix)[:-2]}/{hpix}/{filename}"


def extract_resolution(coadd_file, target_id):
    """Read the resolution matrix of one target in each spectrograph arm.

    Parameters
    ----------
    coadd_file : str or Path
        DESI coadd FITS file.
    target_id : int
        TARGETID to read.

    Returns
    -------
    dict
        ``(wave, res_matrix)`` keyed by the lower-case arm prefix of the HDU name.
        ``res_matrix`` has shape ``(ndiag, nwave_arm)`` in the banded diagonal format.

    Raises
    ------
    ValueError
        If the TARGETID is not in the file.
    """
    hdulist = fits.open(coadd_file, cache=True)
    all_tids = hdulist[1].data["TARGETID"]
    idx = np.where(all_tids == target_id)[0]
    if len(idx) == 0:
        raise ValueError(f"TARGETID {target_id} not found in {coadd_file}")
    idx = idx[0]

    result = {}
    waves = {}
    for h in range(2, len(hdulist)):
        extname = hdulist[h].header["EXTNAME"]
        band = extname.split("_")[0].lower()
        if "WAVELENGTH" in extname:
            waves[band] = hdulist[h].data
        if "RESOLUTION" in extname:
            result[band] = hdulist[h].data[idx]  # (ndiag, nwave_arm)

    hdulist.close()
    return {b: (waves[b], result[b]) for b in result}


def merged_resolution(hdul, row, wave=DESI_WAV):
    """Return one target's banded resolution matrix merged over the b, r and z arms.

    Each arm's matrix is weighted by its inverse variance and the sum is divided by the summed
    inverse variance, as ``desispec.coaddition.coadd_cameras`` merges the cameras. A column with
    zero inverse variance in every arm stays zero.

    Parameters
    ----------
    hdul : astropy.io.fits.HDUList
        Open DESI coadd file with B, R and Z WAVELENGTH, IVAR and RESOLUTION extensions.
    row : int
        Row of the target in the file.
    wave : np.ndarray
        Merged wavelength grid in Angstrom. Each arm's grid must lie on it.

    Returns
    -------
    np.ndarray
        Shape ``(ndiag, wave.size)``, desispec's banded storage, with ``ndiag`` the largest of
        the arms.
    """
    res = {b: np.asarray(hdul[f"{b}_RESOLUTION"].data[row], float) for b in "BRZ"}
    ndiag = max(r.shape[0] for r in res.values())
    rdata, ivar = np.zeros((ndiag, wave.size)), np.zeros(wave.size)

    for b, r in res.items():
        arm_wave = np.asarray(hdul[f"{b}_WAVELENGTH"].data, float)
        cols = np.argmin(np.abs(wave - arm_wave[0])) + np.arange(arm_wave.size)

        if not np.allclose(arm_wave, wave[cols], rtol=0, atol=1e-4):
            raise ValueError(f"the {b} arm grid is not on the merged grid")

        arm_ivar = np.asarray(hdul[f"{b}_IVAR"].data[row], float)
        k = (ndiag - r.shape[0]) // 2
        rdata[k : k + r.shape[0], cols] += arm_ivar * r
        ivar[cols] += arm_ivar

    ok = ivar > 0
    rdata[:, ok] /= ivar[ok]

    return rdata


def resolution_to_sigma_kms(wave, res_banded):
    """Turn a banded resolution matrix into a Gaussian sigma in km/s.

    Treating each row as a Gaussian, the first off-diagonal divided by the diagonal equals
    ``exp(-0.5 / sigma_pix**2)``, which gives sigma in pixels.

    Parameters
    ----------
    wave : np.ndarray
        Wavelength in Angstrom.
    res_banded : np.ndarray
        Resolution matrix in banded format, shape ``(ndiag, nwave)``.

    Returns
    -------
    np.ndarray
        Sigma in km/s at each wavelength. NaN where the ratio is not between 0 and 1.
    """
    ndiag = res_banded.shape[0]
    center = ndiag // 2

    r_center = res_banded[center, :]
    r_off1 = res_banded[center + 1, :]

    # Avoid bad pixels
    valid = (r_center > 1e-6) & (r_off1 > 1e-6)
    ratio = np.full_like(r_center, np.nan)
    ratio[valid] = r_off1[valid] / r_center[valid]

    sigma_pix = np.full_like(ratio, np.nan)
    good = valid & (ratio > 0) & (ratio < 1)
    sigma_pix[good] = np.sqrt(-0.5 / np.log(ratio[good]))

    # Convert pixels to km/s
    dwave = np.gradient(wave)
    sigma_ang = sigma_pix * dwave
    sigma_kms = sigma_ang / wave * C_KMS

    return sigma_kms


def sigma_kms_to_R(wave, sigma_kms):
    """Convert a Gaussian sigma in km/s to resolving power, R = c / (2.355 sigma)."""
    return C_KMS / (2.355 * sigma_kms)


def desi_resolution(wave):
    """Return the median DESI resolving power at each wavelength.

    Parameters
    ----------
    wave : np.ndarray
        Wavelength in Angstrom.

    Returns
    -------
    np.ndarray
        Resolving power R, interpolated from ``LSF_CALIBRATION``.

    Notes
    -----
    The calibration file is written by ``scripts/build_desi_resolution.py`` from the
    resolution matrices of sampled targets and is tracked in git next to this module.
    The function prints a line on every call.
    """
    print("Loading calibrated DESI resolution from resolution matrices...")
    cal = np.load(LSF_CALIBRATION)
    R_median = cal["R_median"]
    wave_cal = cal["wave"]
    return np.interp(wave, wave_cal, R_median)


def build_desi_resolution_matrix(wave=DESI_WAV):
    """Build a sparse matrix that applies the median DESI line spread function.

    Parameters
    ----------
    wave : np.ndarray
        Wavelength in Angstrom. The default is the DESI grid.

    Returns
    -------
    scipy.sparse.csr_matrix
        Shape ``(nwave, nwave)``. Each row is a Gaussian out to 4 sigma that sums to one.
        Multiply a flux vector by it to blur that flux to DESI resolution.
    """
    c_kms = 299792.458
    R = desi_resolution(wave)

    # resolving power to sigma in km/s, then to sigma in pixels
    sigma_kms = c_kms / (2.355 * R)
    dwave = np.gradient(wave)
    dpix_kms = dwave / wave * c_kms
    sigma_pix = sigma_kms / dpix_kms

    n = len(wave)
    mat = lil_matrix((n, n), dtype=np.float64)

    for i in range(n):
        # Kernel extends ±4 sigma
        hw = int(4 * sigma_pix[i]) + 1
        lo = max(0, i - hw)
        hi = min(n, i + hw + 1)

        # Gaussian kernel centered on pixel i
        j = np.arange(lo, hi)
        kernel = np.exp(-0.5 * ((j - i) / sigma_pix[i]) ** 2)
        kernel /= kernel.sum()

        mat[i, lo:hi] = kernel

    return csr_matrix(mat)
