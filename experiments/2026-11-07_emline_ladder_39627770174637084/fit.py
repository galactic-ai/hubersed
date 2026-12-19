"""pocoMC fits of the six-step model ladder of the emission line galaxy 39627770174637084.

Step 1 uses MILES, 2 C3K HR, 3 C3K ER with the median LSF and 4 C3K ER with the DR1 resolution
matrix. Step 5 is step 4 with the weak lines masked and four broad line EWs, and step 6 fits the
recoadd with the model of step 5. The spectra are corrected for Milky Way dust. The priors are those
of the UberSED mocks, with [alpha/Fe] fixed at 0.

COMMAND: fit.slurm, which calls ``fit.py {run,predict} --step <step> --cache <ssp_cache.npz>``.
OUTPUT: results/2026-11-07_emline_ladder_39627770174637084/step<step>/{fit.h5,predict.npz}.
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
from hubersed.fitting.map_fits import LSF
from hubersed.fitting.pocomc_fits import add_worker_options, predict, run, run_on_workers
from hubersed.io.desi import deredden, desi_spectrum, load_resolution_npz, load_spectrum
from hubersed.mocks import seds
from hubersed.mocks.priors import ubersed_params
from hubersed.paths import PATHS
from hubersed.sps.config import library_sigma_floor
from hubersed.sps.line_columns import MASK_LINES, build_columns, line_mask
from hubersed.sps.parameter_file import WAVE_OBS, build_obs

TID = 39627770174637084
EBV = 0.04968  # Milky Way E(B-V) of the DR1 coadd fibermap (SFD)
RES = PATHS["RESULTS"]
OUT = RES / "2026-11-07_emline_ladder_39627770174637084"
MATRICES = RES / "2026-10-09_nautilus_c3k_er_broadline" / str(TID)


def make_params(z, floor, broad=False):
    """Return the UberSED mock parameters with [alpha/Fe] = 0, and the broad lines only if ``broad``."""
    params = ubersed_params(z, floor)
    params["afe"] = dict(N=1, isfree=False, init=0.0)
    if not broad:
        params = {name: value for name, value in params.items() if "broad" not in name}
    return adjust_stochastic_params(params)


def build_library_step(s, lib):
    """Return ([observation], model, source) for the spectrum ``s`` with MILES or C3K HR."""
    sps = library_ladder.make_sps(lib, nebular=True)
    assert sps.ssp.libraries[1] == lib.encode(), sps.ssp.libraries
    z, flux, unc, good, res = library_ladder.load_data(s, lib)
    window = library_ladder.C3K_HR["window"]
    params = make_params(z, 10.0 if lib == "miles" else library_sigma_floor(sps, *window))
    obs = library_ladder.make_obs(z, np.where(good, flux, 0.0), unc, good, res, sps)
    return obs, HyperSpecModel(params), sps


@cache
def build(step):
    """Return ([observation], model, source) of ``step``. Each process builds it once."""
    s = load_spectrum(TID)
    r = load_resolution_npz(MATRICES / f"resolution_matrix{'_rows_ivar' * (step == 6)}.npz")

    if step == 6:  # the recoadd, on the pixels that are good in DR1
        s = desi_spectrum(r["flux"], np.where(s.mask, 0, r["ivar"]), s.redshift.value, TID)

    s = deredden(s, EBV)

    if step <= 2:
        return build_library_step(s, ("miles", "c3k_hr")[step - 1])

    sps = seds._get_sps()
    assert sps.ssp.libraries[1] == b"c3k_er", sps.ssp.libraries

    z, wave = float(s.redshift.value), WAVE_OBS * u.AA
    assert np.allclose(r["wave"], WAVE_OBS, rtol=0, atol=1e-3), "R grid differs from WAVE_OBS"
    flux = to_maggies(wave, s.flux).value
    ivar = ivar_to_maggies(wave, s.uncertainty.quantity).value
    rest = WAVE_OBS / (1 + z)
    good = np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)
    good &= (rest >= seds.REST_WINDOW[0]) & (rest < seds.REST_WINDOW[1])

    params = make_params(z, library_sigma_floor(sps, *seds.REST_WINDOW), broad=step >= 5)
    model = HyperSpecModel(params)

    if step >= 5:
        names = np.char.strip(model.emline_info["name"].astype(str))
        good &= ~line_mask(WAVE_OBS, z, model.emline_info["wave"][np.isin(names, MASK_LINES)])
        model = HyperSpecModel(params, line_columns=build_columns(names))

    flux = np.where(good, flux, 0.0)
    unc = np.where(good, 1 / np.sqrt(np.where(good, ivar, 1.0)), np.inf)

    if step == 3:
        return build_obs(flux, unc, good, resolution=LSF, wavelength=WAVE_OBS), model, sps

    obs = ResolutionMatrixSpectrum(
        wavelength=r["wave"], resolution_matrix=r["res"], flux=flux, uncertainty=unc, mask=good
    )
    obs.rectify()
    return [obs], model, sps


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("action", choices=("run", "predict"))
    p.add_argument("--step", type=int, choices=range(1, 7), required=True)
    add_worker_options(p)
    args = p.parse_args()
    options = dict(n_max_steps=300, save_every=2) if args.action == "run" else {}
    action = partial({"run": run, "predict": predict}[args.action], partial(build, args.step),
                     OUT / f"step{args.step}" / "fit.h5", **options)  # fmt: skip
    run_on_workers(action, args.cache, args.workers, args.mpi)
