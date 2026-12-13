"""Continuum-flow latent tags and a line-based source class."""

import numpy as np

TAGS = ("cont10latent", "cont15latent")


LAM_MAX = 9824.0  # DESI red-arm cutoff; Halpha 6563 leaves it at z = 0.497


def source_class(S, i, z):
    """Classify one galaxy as emission, weak emission or continuum from its line fits.

    When the observed Halpha wavelength is below LAM_MAX the class uses the Halpha S/N and
    equivalent width. Otherwise it uses the strongest of Hbeta, [OIII]5007 and the weaker
    [OII] line, together with how many of five line groups have S/N above 3.

    Parameters
    ----------
    S : astropy.io.fits.FITS_rec
        The FASTSPEC table.
    i : int
        Row of the galaxy in S.
    z : float
        Redshift used to place Halpha.

    Returns
    -------
    str
        ``"emission"``, ``"weak-em"`` or ``"continuum"``.
    """

    def snr(ln):
        """Return the S/N of line ln in row i, or 0 when its inverse variance is not positive."""
        f, iv = float(S[f"{ln}_FLUX"][i]), float(S[f"{ln}_FLUX_IVAR"][i])
        return f * np.sqrt(iv) if iv > 0 else 0.0

    if 6563.0 * (1 + z) < LAM_MAX:
        ew, s_ha = float(S["HALPHA_EW"][i]), snr("HALPHA")
        if s_ha > 5 and ew > 10:
            return "emission"
        return "weak-em" if s_ha > 5 and ew > 3 else "continuum"

    strong = max(snr("HBETA"), snr("OIII_5007"), min(snr("OII_3726"), snr("OII_3729")))
    nspec = sum(
        x > 3
        for x in [
            snr("OIII_5007"),
            snr("NII_6584"),
            snr("OI_6300"),
            min(snr("SII_6716"), snr("SII_6731")),
            min(snr("OII_3726"), snr("OII_3729")),
        ]
    )
    if strong > 5 and nspec >= 2:
        return "emission"
    return "weak-em" if strong > 3 else "continuum"
