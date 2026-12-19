"""Data and source of the MILES and C3K HR steps of the model ladders.

The MILES step fits the data as they are and sets the library resolution to zero. The C3K HR step
degrades the data to the library resolution plus 10 km/s in quadrature, because prospect smooths the
model by sqrt(res^2 - lib^2).
"""

import astropy.units as u
import numpy as np
from prospect.sources.galaxy_basis import SSPBasis

from hubersed.conversion import ivar_to_maggies, to_maggies
from hubersed.fitting.map_fits import LSF
from hubersed.io.desi import load_spectrum
from hubersed.sps.parameter_file import WAVE_OBS, build_cue_sps, build_obs, build_sps
from hubersed.sps.rebin import C_KMS, LIBRARIES, _library_sigma_obs_A, degrade_to_library

MILES_REST = (3601.8, 7400.8)  # fitted rest frame window of the MILES step in Angstrom
C3K_HR = dict(
    R=C_KMS / (2.355 * np.hypot(C_KMS / (2.355 * LIBRARIES["c3k_hr"]["R"]), 10.0)),
    window=LIBRARIES["c3k_hr"]["window"],
)


def load_data(tid, lib):
    """Load the DR1 coadd of one target for the step that uses ``lib``.

    Parameters
    ----------
    tid : int
        DESI TARGETID.
    lib : str
        "miles" or "c3k_hr".

    Returns
    -------
    z : float
        Redshift.
    flux, unc : np.ndarray
        Flux and uncertainty in maggies on ``WAVE_OBS``.
    good : np.ndarray
        True for the fitted pixels.
    res : np.ndarray
        Resolution of ``flux`` as a Gaussian sigma in km/s.
    """
    s = load_spectrum(tid)
    z = float(s.redshift.value)
    flux = to_maggies(WAVE_OBS * u.AA, s.flux).value
    ivar = ivar_to_maggies(WAVE_OBS * u.AA, s.uncertainty.quantity).value
    good = ~s.mask & np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)
    if lib == "miles":
        rest = WAVE_OBS / (1 + z)
        good &= (rest >= MILES_REST[0]) & (rest <= MILES_REST[1])
        res = LSF
    else:
        # zero the masked pixels first so a NaN does not spread through the convolution
        flux, ivar = np.where(good, flux, 0.0), np.where(good, ivar, 0.0)
        flux, ivar, in_lib = degrade_to_library(WAVE_OBS, flux, ivar, z, C3K_HR, keep_ivar=True)
        good &= in_lib
        sigma, _ = _library_sigma_obs_A(WAVE_OBS, z, C3K_HR)
        res = np.maximum(LSF, np.where(in_lib, sigma / WAVE_OBS * C_KMS, 0.0))
    unc = 1.0 / np.sqrt(np.where(good, ivar, np.inf))
    return z, flux, unc, good, res


def make_sps(lib, nebular):
    """Return the Cue source if ``nebular``, else plain FSPS, with zero resolution for MILES."""
    if lib == "miles":
        SSPBasis.spectral_resolution = property(lambda self: np.zeros_like(self.ssp.wavelengths))
    return build_cue_sps() if nebular else build_sps(zero_library_resolution=lib == "miles")


def make_obs(z, flux, unc, good, res, sps):
    """Return the spectrum as a list of one prospect observation.

    Masked and padded pixels get at least the library resolution plus 10 km/s, because prospect
    refuses data that are sharper than the library there too.
    """

    def floor(wave):
        lib = np.interp(wave, sps.wavelengths * (1 + z), sps.spectral_resolution)
        return np.hypot(lib, 10.0)

    res = np.where(good, res, np.maximum(res, floor(WAVE_OBS)))
    (obs,) = build_obs(spec=flux, unc=unc, mask=good, resolution=res, wavelength=WAVE_OBS)
    wave = obs.padded_wavelength
    pad = (wave < WAVE_OBS[0]) | (wave > WAVE_OBS[-1])
    obs.padded_resolution[pad] = np.maximum(obs.padded_resolution[pad], floor(wave[pad]))
    return [obs]
