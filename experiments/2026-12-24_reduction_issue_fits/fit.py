"""pocoMC fits of three galaxies with a faulty SV3 blue end and of a good repeat of each.

QUESTION: does the UberSED model fit a spectrum with a wrong blue end, and how far do mass, age, dust
and metallicity move from the fit of the good repeat?
The model, priors and pocoMC settings are those of 2026-12-23_dusty_spirals.

COMMAND: fit.slurm, which calls ``fit.py {run,predict} --target <0-5> --cache <ssp_cache.npz>``.
OUTPUT: results/2026-12-24_reduction_issue_fits/<TARGETID>_{sv3,repeat}/{fit.h5,predict.npz}.
"""

import argparse
from functools import cache, partial

import astropy.units as u
import numpy as np
from prospect.models.sedmodel import HyperSpecModel
from prospect.models.templates import adjust_stochastic_params
from prospect.observation import ResolutionMatrixSpectrum

from hubersed.conversion import ivar_to_maggies, to_maggies
from hubersed.fitting.pocomc_fits import add_worker_options, predict, run, run_on_workers
from hubersed.io.desi import deredden, desi_spectrum
from hubersed.mocks import seds
from hubersed.mocks.priors import ubersed_params
from hubersed.paths import PATHS
from hubersed.sps.config import library_sigma_floor
from hubersed.sps.line_columns import MASK_LINES, build_columns, line_mask

TARGETS = (39627782342312465, 39633404962014079, 39633443801270453)
SPECTRA = [f"{tid}_{name}" for tid in TARGETS for name in ("sv3", "repeat")]
OUT = PATHS["RESULTS"] / "2026-12-24_reduction_issue_fits"


def build_ubersed(path):
    """Return ([observation], model, source) of one saved spectrum with the UberSED model."""
    with np.load(path) as d:
        wave, res, z = d["wave"].astype(float), d["res"].astype(float), float(d["z"])
        s = deredden(desi_spectrum(d["flux"], d["ivar"], z, 0), float(d["ebv"]))

    sps = seds._get_sps()
    assert sps.ssp.libraries[1] == b"c3k_er", sps.ssp.libraries
    params = ubersed_params(z, library_sigma_floor(sps, *seds.REST_WINDOW))
    params = adjust_stochastic_params(params)
    info = HyperSpecModel(params).emline_info
    names = np.char.strip(info["name"].astype(str))
    model = HyperSpecModel(params, line_columns=build_columns(names))

    flux = to_maggies(wave * u.AA, s.flux).value
    ivar = ivar_to_maggies(wave * u.AA, s.uncertainty.quantity).value
    rest = wave / (1 + z)
    good = np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)
    good &= (rest >= seds.REST_WINDOW[0]) & (rest < seds.REST_WINDOW[1])
    good &= ~line_mask(wave, z, info["wave"][np.isin(names, MASK_LINES)])

    obs = ResolutionMatrixSpectrum(
        wavelength=wave,
        resolution_matrix=res,
        flux=np.where(good, flux, 0.0),
        uncertainty=np.where(good, 1 / np.sqrt(np.where(good, ivar, 1.0)), np.inf),
        mask=good,
    )
    obs.rectify()
    return [obs], model, sps


@cache
def build(name):
    """Return ([observation], model, source) of one spectrum. Each process builds it once."""
    return build_ubersed(OUT / name / "spectrum.npz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("action", choices=("run", "predict"))
    p.add_argument("--target", type=int, choices=range(6), required=True)
    add_worker_options(p)
    args = p.parse_args()
    name = SPECTRA[args.target]
    options = dict(n_effective=4000, n_active=2000, n_steps=64, n_max_steps=960, save_every=1)
    options = options if args.action == "run" else {}
    action = {"run": run, "predict": predict}[args.action]
    action = partial(action, partial(build, name), OUT / name / "fit.h5", **options)
    run_on_workers(action, args.cache, args.workers, args.mpi)
