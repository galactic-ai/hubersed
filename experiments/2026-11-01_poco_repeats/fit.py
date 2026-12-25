"""pocoMC fits of the quiescent outlier 39633451376184624 with the full UberSED priors.

Step 1 uses MILES, and 2 C3K ER with the DR1 resolution matrix, both with [alpha/Fe] fixed at 0. Step 3
is step 2 with free [alpha/Fe], the UberSED model. Step 4 fits the DR1 sv3 dark repeat with the model of
step 3. All steps have Cue gas. Steps 2-4 also have broad lines and mask the weak lines, which need the
resolution matrix. The sky lines are not masked, because the mask hides Halpha at this redshift. The
spectra are corrected for Milky Way dust. The fits use more particles and MCMC steps than pocoMC's
defaults, as its docs advise for hard problems.
Until 2026-12-24 this script fitted 39633332836764152, without gas.

COMMAND: fit.slurm, which calls ``fit.py {run,predict} --step <step> --cache <ssp_cache.npz>``.
OUTPUT: results/2026-11-01_poco_repeats/39633451376184624/step<step>/{fit.h5,predict.npz}.
"""

import argparse
from functools import cache, partial

import astropy.units as u
import numpy as np
from prospect.models.sedmodel import HyperSpecModel
from prospect.models.templates import adjust_stochastic_params
from prospect.observation import ResolutionMatrixSpectrum

from hubersed.conversion import ivar_to_maggies, to_maggies
from hubersed.fitting import library_ladder
from hubersed.fitting.pocomc_fits import add_worker_options, predict, run, run_on_workers
from hubersed.io.desi import deredden, desi_spectrum
from hubersed.mocks import seds
from hubersed.mocks.priors import ubersed_params
from hubersed.paths import PATHS
from hubersed.sps.config import library_sigma_floor
from hubersed.sps.line_columns import MASK_LINES, build_columns, line_mask

TID = 39633451376184624
OUT = PATHS["RESULTS"] / "2026-11-01_poco_repeats" / str(TID)


def solar_params(z, floor):
    """Return the UberSED mock parameters with [alpha/Fe] = 0."""
    params = ubersed_params(z, floor)
    params["afe"] = dict(N=1, isfree=False, init=0.0)
    return params


def build_miles(path):
    """Return ([observation], model, source) of one spectrum with MILES, without broad lines."""
    with np.load(path) as d:
        s = desi_spectrum(d["flux"], d["ivar"], float(d["z"]), TID)
        s = deredden(s, float(d["ebv"]))
    sps = library_ladder.make_sps("miles", nebular=True)
    assert sps.ssp.libraries[1] == b"miles", sps.ssp.libraries
    z, flux, unc, good, res = library_ladder.load_data(s, "miles")
    params = {k: v for k, v in solar_params(z, 10.0).items() if "broad" not in k}
    obs = library_ladder.make_obs(z, np.where(good, flux, 0.0), unc, good, res, sps)
    return obs, HyperSpecModel(adjust_stochastic_params(params)), sps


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
def build(step):
    """Return ([observation], model, source) of ``step``. Each process builds it once."""
    path = OUT / ("repeat" if step == 4 else "sv3") / "spectrum.npz"
    if step == 1:
        return build_miles(path)
    obs, model, sps = build_ubersed(path)
    if step == 2:
        z = float(np.squeeze(model.params["zred"]))
        params = adjust_stochastic_params(
            solar_params(z, library_sigma_floor(sps, *seds.REST_WINDOW))
        )
        names = np.char.strip(model.emline_info["name"].astype(str))
        model = HyperSpecModel(params, line_columns=build_columns(names))
    return obs, model, sps


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("run", "predict"))
    p.add_argument("--step", type=int, choices=range(1, 5), required=True)
    add_worker_options(p)
    args = p.parse_args()
    options = dict(n_effective=4000, n_active=2000, n_steps=64, n_max_steps=960, save_every=1)
    options = options if args.action == "run" else {}
    action = partial({"run": run, "predict": predict}[args.action], partial(build, args.step),
                     OUT / f"step{args.step}" / "fit.h5", **options)  # fmt: skip
    run_on_workers(action, args.cache, args.workers, args.mpi)
