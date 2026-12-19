"""Ladder steps 9-10 of 39627770174637084 with masked weak lines and sampled broad line EWs.

Step 9 fits the DR1 coadd and step 10 the recoadd. The lines of MASK_LINES are masked. The broad H,
[OII], [OIII] and [NII] fluxes come from four rest-frame EWs with uniform priors from zero to the
limits of ion_limits.json. Prospector runs pocoMC. The workers of the node share one set of SSPs.

COMMAND: from the repository root, on one node with a C3K ER python-fsps build on PYTHONPATH,
``SPS_HOME=<fsps> .venv/bin/python experiments/2026-11-25_emline_masked_broad/fit.py run --step 9
--cache <ssp_cache.npz>``. Use ``predict`` after the fit. A rerun resumes from the newest state.
On several nodes, launch one ``python -m mpi4py fit.py run --mpi`` per node with the same options.
OUTPUT: results/2026-11-25_emline_masked_broad/<STEMS[step]>/ (pmc_<i>.state, .h5, predict.npz).
"""

import argparse
import json
from functools import cache, partial

import astropy.units as u
import numpy as np
from prospect.models.priors import LogUniform, TopHat
from prospect.models.sedmodel import HyperSpecModel
from prospect.observation import ResolutionMatrixSpectrum

from hubersed.conversion import DESI_FLAM, ivar_to_maggies, to_maggies
from hubersed.fitting.pocomc_fits import add_worker_options, predict, run, run_on_workers
from hubersed.io.desi import load_resolution_npz, load_spectrum
from hubersed.mocks import seds
from hubersed.paths import PATHS
from hubersed.sps.config import build_continuum_model, build_full_cue_model, library_sigma_floor
from hubersed.sps.line_columns import (
    BROAD_EW,
    MASK_LINES,
    add_line_params,
    build_columns,
    line_mask,
)
from hubersed.sps.parameter_file import WAVE_OBS
from hubersed.sps.utils import universe_age_gyr

TID = 39627770174637084
RES = PATHS["RESULTS"]
OUT = RES / "2026-11-25_emline_masked_broad"
RECOADD = RES / "2026-10-09_nautilus_c3k_er_broadline" / str(TID)
MATRICES = {9: RECOADD / "resolution_matrix.npz", 10: RECOADD / "resolution_matrix_rows_ivar.npz"}
LIMITS = RES / "2026-11-06_line_ew_prior" / "ion_limits.json"
STEMS = {9: "step9_dr1_masked_broad_neff1024", 10: "step10_recoadd_masked_broad_neff1024"}


def load_data(step):
    """Return the redshift, flux and uncertainty in maggies, good pixels and R file of ``step``."""
    s = load_spectrum(TID)
    z = float(s.redshift.value)
    r = load_resolution_npz(MATRICES[step])
    assert np.allclose(r["wave"], WAVE_OBS, rtol=0, atol=1e-3), "R grid differs from WAVE_OBS"
    wave, rest = WAVE_OBS * u.AA, WAVE_OBS / (1 + z)
    flux = to_maggies(wave, s.flux).value
    ivar = ivar_to_maggies(wave, s.uncertainty.quantity).value
    good = np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)
    good &= (rest >= seds.REST_WINDOW[0]) & (rest < seds.REST_WINDOW[1])
    if step == 10:
        good &= r["ivar"] > 0
        flux = to_maggies(wave, r["flux"] * DESI_FLAM).value
        ivar = ivar_to_maggies(wave, r["ivar"] * DESI_FLAM**-2).value
    unc = 1 / np.sqrt(np.where(good, ivar, 1.0))
    return z, flux, unc, good, r


@cache
def build(step=9):
    """Return ([observation], model, source) of ``step``. Each process builds it once."""
    sps = seds._get_sps()
    assert sps.ssp.libraries[1] == b"c3k_er", sps.ssp.libraries
    z, flux, unc, good, r = load_data(step)

    floor = library_sigma_floor(sps, *seds.REST_WINDOW)
    cont_model, cont_params = build_continuum_model(z, sigma_floor=floor)
    _, params = build_full_cue_model(cont_params, cont_model.theta, cont_model)
    params["tau_in"].update(isfree=False, init=universe_age_gyr(z))
    params["sigma_reg"].update(prior=LogUniform(mini=0.1, maxi=3.0))
    params["tau_eq"].update(init=0.1, prior=LogUniform(mini=0.01, maxi=1.0))
    params["sigma_dyn"].update(init=0.05, prior=LogUniform(mini=0.01, maxi=1.0))
    params["tau_dyn"].update(init=0.005, prior=LogUniform(mini=0.001, maxi=0.02))
    add_line_params(params)
    limits = json.loads(LIMITS.read_text())
    for column, name in BROAD_EW.items():
        prior = TopHat(mini=0.0, maxi=limits[column])
        params[name] = dict(N=1, isfree=True, init=0.1 * limits[column], prior=prior)

    info = HyperSpecModel(params).emline_info
    names = np.char.strip(info["name"].astype(str))
    good &= ~line_mask(WAVE_OBS, z, info["wave"][np.isin(names, MASK_LINES)])
    obs = ResolutionMatrixSpectrum(
        wavelength=r["wave"],
        resolution_matrix=r["res"],
        flux=np.where(good, flux, 0.0),
        uncertainty=np.where(good, unc, np.inf),
        mask=good,
    )
    obs.rectify()
    return [obs], HyperSpecModel(params, line_columns=build_columns(names)), sps


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("action", choices=("run", "predict"))
    p.add_argument("--step", type=int, choices=sorted(STEMS), default=9)
    add_worker_options(p)
    args = p.parse_args()
    target = (partial(build, args.step), OUT / STEMS[args.step] / f"{STEMS[args.step]}.h5")
    if args.action == "run":
        action = partial(run, *target, n_max_steps=300, save_every=2)
    else:
        action = partial(predict, *target)
    run_on_workers(action, args.cache, args.workers, args.mpi)
