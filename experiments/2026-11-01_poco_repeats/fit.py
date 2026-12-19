"""pocoMC fits of the continuum outliers of targets.txt, one model ladder step at a time (#17).

Step dr1 is C3K ER with free afe on the DR1 coadd and its resolution matrix. Step afe0 fixes afe at 0
and recoadd fits the SV3 recoadd. The steps miles, c3k_hr and c3k_hr_afe fit the data of
hubersed.fitting.library_ladder. Prospector runs pocoMC. The workers of the node share one set of
SSPs.

COMMAND: from the repository root, on one node with the step's python-fsps build on PYTHONPATH,
``SPS_HOME=<fsps> .venv/bin/python experiments/2026-11-01_poco_repeats/fit.py --tid <TARGETID>
--step dr1 --cache <ssp_cache.npz>``. A rerun resumes from the newest state. On several nodes, launch
one ``python -m mpi4py fit.py --mpi`` per node with the same options.
OUTPUT: results/2026-11-01_poco_repeats/<TARGETID>/<step>/poco_neff1024/ (pmc_<i>.state, fit.h5), for
dr1 without the <step> folder.
"""

import argparse
import sys
import types
from functools import cache, partial

import astropy.units as u
import dill
import fsps
import numpy as np
import pocomc as pc
from prospect.models.priors import LogUniform, TopHat
from prospect.models.sedmodel import HyperSpecModel
from prospect.observation import ResolutionMatrixSpectrum

from hubersed.conversion import DESI_FLAM, ivar_to_maggies, to_maggies
from hubersed.fitting import library_ladder
from hubersed.fitting.pocomc_fits import add_worker_options, run, run_on_workers
from hubersed.io.desi import load_resolution_npz, load_spectrum
from hubersed.mocks import seds
from hubersed.paths import PATHS
from hubersed.sps.config import build_continuum_model
from hubersed.sps.parameter_file import WAVE_OBS, build_sps
from hubersed.sps.utils import universe_age_gyr

OUT = PATHS["RESULTS"] / "2026-11-01_poco_repeats"
STEPS = {  # stellar library, and whether afe is absent, zero or free
    "miles": ("miles", "none"),
    "c3k_hr": ("c3k_hr", "zero"),
    "c3k_hr_afe": ("c3k_hr", "free"),
    "afe0": ("c3k_er", "zero"),
    "dr1": ("c3k_er", "free"),
    "recoadd": ("c3k_er", "free"),
}


def run_folder(tid, step):
    """Return the folder of the states of one fit."""
    return OUT / str(tid) / ("" if step == "dr1" else step) / "poco_neff1024"


def load_run(tid, step):
    """Return the sampler of one finished fit, without its likelihood."""
    # the states of the 2026-11 runs name their likelihood by this module, which is gone
    sys.modules["fitpoco_quies"] = types.ModuleType("fitpoco_quies")
    sys.modules["fitpoco_quies"].loglike_unit = None
    sampler = pc.Sampler.__new__(pc.Sampler)
    sampler.__dict__.update(dill.loads((run_folder(tid, step) / "pmc_final.state").read_bytes()))
    return sampler


def load_data(tid, step):
    """Return z, flux and uncertainty in maggies, good pixels and the R file of a C3K ER step."""
    s = load_spectrum(tid)
    z = float(s.redshift.value)
    if step == "recoadd":
        r = load_resolution_npz(OUT / str(tid) / "recoadd" / "resolution_matrix_rows_ivar.npz")
        flux, ivar = r["flux"] * DESI_FLAM, r["ivar"] * DESI_FLAM**-2
    else:
        r = load_resolution_npz(OUT / str(tid) / "resolution_matrix.npz")
        flux, ivar = s.flux, s.uncertainty.quantity
    assert np.allclose(r["wave"], WAVE_OBS, rtol=0, atol=1e-3), "R grid differs from WAVE_OBS"
    rest = WAVE_OBS / (1 + z)
    flux = to_maggies(WAVE_OBS * u.AA, flux).value
    ivar = ivar_to_maggies(WAVE_OBS * u.AA, ivar).value
    good = ~s.mask & (r["ivar"] > 0) & np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)
    good &= (rest >= seds.REST_WINDOW[0]) & (rest < seds.REST_WINDOW[1])
    unc = np.where(good, 1 / np.sqrt(np.where(good, ivar, 1.0)), np.inf)
    return z, np.where(good, flux, 0.0), unc, good, r


def make_model(z, step):
    """Return the stellar continuum model of ``step`` at redshift ``z``."""
    _, params = build_continuum_model(z)
    params["add_neb_emission"] = dict(N=1, isfree=False, init=False)
    params["tau_in"].update(isfree=False, init=universe_age_gyr(z))
    params["sigma_reg"].update(isfree=True, prior=LogUniform(mini=0.1, maxi=3.0))
    params["tau_eq"].update(isfree=True, init=0.1, prior=LogUniform(mini=0.01, maxi=1.0))
    params["sigma_dyn"].update(isfree=True, init=0.05, prior=LogUniform(mini=0.01, maxi=1.0))
    params["tau_dyn"].update(isfree=True, init=0.005, prior=LogUniform(mini=0.001, maxi=0.02))
    afe = STEPS[step][1]
    if afe != "none":  # logzsol is then [Fe/H], not [Z/H]
        prior = TopHat(mini=-0.2, maxi=0.6)
        params["afe"] = dict(N=1, isfree=afe == "free", init=0.0, prior=prior)
    return HyperSpecModel(params)


@cache
def build(tid, step):
    """Return ([observation], model, source) of one fit. Each process builds it once."""
    lib = STEPS[step][0]
    if lib != "c3k_er":
        z, flux, unc, good, res = library_ladder.load_data(load_spectrum(tid), lib)
        sps = library_ladder.make_sps(lib, nebular=False)
        obs = library_ladder.make_obs(z, flux, unc, good, res, sps)
    else:
        z, flux, unc, good, r = load_data(tid, step)
        sps = build_sps(zero_library_resolution=False)
        assert fsps.fsps.driver.get_nafe() == 5, "FSPS was built without AFE_FLAG"
        obs = [
            ResolutionMatrixSpectrum(
                wavelength=r["wave"],
                resolution_matrix=r["res"],
                flux=flux,
                uncertainty=unc,
                mask=good,
            )
        ]
        obs[0].rectify()
    assert sps.ssp.libraries[1] == lib.encode(), sps.ssp.libraries
    return obs, make_model(z, step), sps


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tid", type=int, required=True)
    p.add_argument("--step", choices=STEPS, default="dr1")
    add_worker_options(p)
    args = p.parse_args()
    h5 = run_folder(args.tid, args.step) / "fit.h5"
    action = partial(run, partial(build, args.tid, args.step), h5, save_every=1)
    run_on_workers(action, args.cache, args.workers, args.mpi)
