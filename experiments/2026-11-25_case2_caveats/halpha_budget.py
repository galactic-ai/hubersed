"""Halpha that the young stars in the fits of the case-2 galaxy would make, against its spectrum.

QUESTION: does the spectrum of 39633332836764152 allow the stars younger than 10 Myr in its fits?
HYPOTHESIS: none registered. A rough estimate before the run gave far more Halpha than observed.
INPUTS: the four fits of 2026-11-01_poco_repeats.
SEED: none. The 1000 draws of each fit are those of predict.npz.
COMMAND: ``uv run --no-sync python experiments/2026-11-25_case2_caveats/halpha_budget.py``.
RESULT: 2026-12-21. The median draws of steps 1 to 4 make 43, 77, 93 and 91 times the 3 sigma limit of 8.2
to 8.5e-17 erg/s/cm2, and 0, 4.5, 0.4 and 0.1% of the draws are under it. Older stars make 1.0 to 1.3e-17.
Assumptions: gas in the fibre absorbs every ionizing photon (case B). It is as broad as the stars and
sits behind the dust of the fit. The stars have [alpha/Fe] = 0 in every step.
FIGURES: none. Table halpha_budget.ecsv in results/2026-11-25_case2_caveats/.
"""

# %%
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.cosmology import Planck18
from astropy.table import Table
from cuejax.utils import calcQ
from prospect.sources.fake_fsps import attenuate
from scipy.optimize import curve_fit
from scipy.stats import norm

from hubersed.conversion import to_flambda
from hubersed.fitting.pocomc_fits import load_fit
from hubersed.io.desi import load_spectrum
from hubersed.paths import PATHS
from hubersed.sps.lsf import C_KMS
from hubersed.sps.parameter_file import build_sps

TID = 39633332836764152
FITS = PATHS["RESULTS"] / "2026-11-01_poco_repeats" / str(TID)
OUT = PATHS["RESULTS"] / Path(__file__).resolve().parent.name
HALPHA = 6564.61  # vacuum A

z = float(load_spectrum(TID).redshift.value)
sps = build_sps(zero_library_resolution=False)


# %%
def measured(pred, sigma):
    """Return the Halpha flux in the residual of a fit and its error, in 1e-17 erg/s/cm2.

    Halpha, [N II] and a constant are fitted together. The lines have a width of ``sigma`` km/s.
    """
    use = pred["mask"] & (np.abs(pred["wave"] / (1 + z) - HALPHA) < 60)
    wave = pred["wave"][use].astype(float)
    flam = to_flambda(wave * u.AA, np.ones(wave.size) * u.mgy).value

    def model(wave, halpha, nii, constant):
        blue, ha, red = (
            norm.pdf(wave, w * (1 + z), w * (1 + z) * sigma / C_KMS)
            for w in (6549.86, HALPHA, 6585.27)
        )
        return halpha * ha + nii * (red + blue / 2.96) + constant

    residual, error = (pred["flux"] - pred["spec_ml"])[use] * flam, pred["unc"][use] * flam
    best, cov = curve_fit(model, wave, residual, (0, 0, 0), sigma=error, absolute_sigma=True)
    return best[0], cov[0, 0] ** 0.5


def predicted(draws, edges, ssfr):
    """Return the Halpha flux from stars below and above 10 Myr in each draw, in 1e-17 erg/s/cm2."""
    agebins = np.log10(np.column_stack([edges[:-1], edges[1:]]) * 1e9)
    mass = ssfr * 10 ** draws["logmass_surv"].data[:, None] * np.diff(edges) * 1e9
    flux = []
    for d, m in zip(draws, mass, strict=True):
        wave = sps.get_galaxy_spectrum(agebins=agebins, mass=m, logzsol=d["logzsol"])[0]
        photons = [calcQ(wave, spec * 3.839e33) for spec in sps.ssp._csp_young_old]
        # transmission of the young stars, which also sit behind dust1, and of the older ones
        dust = attenuate(1.0, np.array([HALPHA]), dust_type=4, dust_index=d["dust_index"],
                         dust2=d["dust2"], dust1_index=-1.0, dust1=d["dust_ratio"] * d["dust2"])  # fmt: skip
        flux.append(1.37e-12 * np.array(photons) * np.ravel(dust))  # erg per photon at 10^4 K
    area = 4 * np.pi * Planck18.luminosity_distance(z).to_value(u.cm) ** 2
    return np.array(flux).T / area / 1e-17


# %%
rows = []
for step in (1, 2, 3, 4):
    pred, _, draws, (edges, ssfr) = load_fit(FITS / f"step{step}")
    flux, error = measured(pred, np.median(draws["sigma_smooth"]))
    limit = max(flux, 0) + 3 * error
    young, old = predicted(draws, edges, ssfr)
    allowed = np.mean(young + old < limit)
    rows.append(
        (step, flux, error, limit, *np.percentile(young, (16, 50, 84)), np.median(old), allowed)
    )
names = ("step", "halpha", "error", "limit", "young16", "young50", "young84", "old50", "allowed")
table = Table(rows=rows, names=names)
table.round(3)
table.pprint_all()
table.write(OUT / "halpha_budget.ecsv", overwrite=True)
