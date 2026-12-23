"""pocoMC fits of the four-step model ladder of the quiescent galaxy 39633332836764152.

Step 1 uses MILES, and 2 C3K ER with the DR1 resolution matrix, both with [alpha/Fe] fixed at 0. Step 3
is step 2 with free [alpha/Fe], and step 4 fits the recoadd with the model of step 3. The models hold
stars and dust, no gas. The spectra are corrected for Milky Way dust. The priors are those of the
UberSED mocks. The fits use more particles and MCMC steps than pocoMC's defaults, as its docs advise
for hard problems.

COMMAND: fit.slurm, which calls ``fit.py {run,predict} --step <step> --cache <ssp_cache.npz>``.
OUTPUT: results/2026-11-01_poco_repeats/39633332836764152/step<step>/{fit.h5,predict.npz}.
"""

import argparse
from functools import cache, partial

import astropy.units as u
import fsps
import numpy as np
from prospect.models.sedmodel import HyperSpecModel
from prospect.models.templates import adjust_stochastic_params
from prospect.observation import ResolutionMatrixSpectrum

from hubersed.conversion import ivar_to_maggies, to_maggies
from hubersed.fitting import library_ladder
from hubersed.fitting.pocomc_fits import add_worker_options, predict, run, run_on_workers
from hubersed.io.desi import deredden, desi_spectrum, load_resolution_npz, load_spectrum
from hubersed.mocks import seds
from hubersed.mocks.priors import ubersed_params
from hubersed.paths import PATHS
from hubersed.sps.config import library_sigma_floor
from hubersed.sps.parameter_file import WAVE_OBS, build_sps

TID = 39633332836764152
EBV = 0.006545  # Milky Way E(B-V) (SFD), from FastSpecFit
OUT = PATHS["RESULTS"] / "2026-11-01_poco_repeats" / str(TID)
GAS = ("gas_", "eline_", "ew_broad", "r_broad", "neb", "add_neb", "use_")


def make_model(z, floor, step):
    """Return the model of ``step``, with the UberSED mock parameters that do not describe gas."""
    params = {k: v for k, v in ubersed_params(z, floor).items() if not k.startswith(GAS)}
    params["add_neb_emission"] = dict(N=1, isfree=False, init=False)
    if step <= 2:
        params["afe"] = dict(N=1, isfree=False, init=0.0)
    return HyperSpecModel(adjust_stochastic_params(params))


@cache
def build(step):
    """Return ([observation], model, source) of ``step``. Each process builds it once."""
    s = load_spectrum(TID)
    matrix = "recoadd/resolution_matrix_rows_ivar.npz" if step == 4 else "resolution_matrix.npz"
    r = load_resolution_npz(OUT / matrix)

    if step == 4:  # the recoadd, on the pixels that are good in DR1
        s = desi_spectrum(r["flux"], np.where(s.mask, 0, r["ivar"]), s.redshift.value, TID)

    s = deredden(s, EBV)

    if step == 1:
        sps = library_ladder.make_sps("miles", nebular=False)
        assert sps.ssp.libraries[1] == b"miles", sps.ssp.libraries
        z, flux, unc, good, res = library_ladder.load_data(s, "miles")
        obs = library_ladder.make_obs(z, np.where(good, flux, 0.0), unc, good, res, sps)
        return obs, make_model(z, 10.0, step), sps

    sps = build_sps(zero_library_resolution=False)
    assert sps.ssp.libraries[1] == b"c3k_er", sps.ssp.libraries
    assert fsps.fsps.driver.get_nafe() == 5, "FSPS was built without AFE_FLAG"

    z, wave = float(s.redshift.value), WAVE_OBS * u.AA
    assert np.allclose(r["wave"], WAVE_OBS, rtol=0, atol=1e-3), "R grid differs from WAVE_OBS"
    flux = to_maggies(wave, s.flux).value
    ivar = ivar_to_maggies(wave, s.uncertainty.quantity).value
    rest = WAVE_OBS / (1 + z)
    good = np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)
    good &= (rest >= seds.REST_WINDOW[0]) & (rest < seds.REST_WINDOW[1])

    obs = ResolutionMatrixSpectrum(
        wavelength=r["wave"],
        resolution_matrix=r["res"],
        flux=np.where(good, flux, 0.0),
        uncertainty=np.where(good, 1 / np.sqrt(np.where(good, ivar, 1.0)), np.inf),
        mask=good,
    )
    obs.rectify()
    return [obs], make_model(z, library_sigma_floor(sps, *seds.REST_WINDOW), step), sps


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
