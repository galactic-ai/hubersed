"""pocoMC fits of the post-starburst 39633421919584782 with a stochastic and a post-starburst SFH.

Both models are C3K ER stars with free [alpha/Fe], Cue gas and the DR1 resolution matrix, without
broad lines. The model stochastic has the SFH of the UberSED mocks, and psb the continuity
post-starburst SFH of prospector. All other priors are those of the UberSED mocks. The spectrum is
corrected for Milky Way dust.

COMMAND: fit.slurm, which calls ``fit.py {run,predict} --model <model> --cache <ssp_cache.npz>``.
OUTPUT: results/2026-11-14_poco_psb_sfh/39633421919584782/<model>/{fit.h5,predict.npz}.
"""

import argparse
import copy
from functools import cache, partial

import astropy.units as u
import fsps
import numpy as np
from prospect.models.sedmodel import HyperSpecModel, SpecModel
from prospect.models.templates import TemplateLibrary, adjust_stochastic_params
from prospect.observation import ResolutionMatrixSpectrum

from hubersed.conversion import ivar_to_maggies, to_maggies
from hubersed.fitting.pocomc_fits import add_worker_options, predict, run, run_on_workers
from hubersed.io.desi import deredden, load_resolution_npz, load_spectrum
from hubersed.mocks import seds
from hubersed.mocks.priors import ubersed_params
from hubersed.paths import PATHS
from hubersed.sps.config import library_sigma_floor
from hubersed.sps.parameter_file import WAVE_OBS
from hubersed.sps.utils import universe_age_gyr

TID = 39633421919584782
EBV = 0.011994  # Milky Way E(B-V) (SFD), from FastSpecFit
OUT = PATHS["RESULTS"] / "2026-11-14_poco_psb_sfh" / str(TID)
MODELS = ("stochastic", "psb")
HYPERS = ("sigma_reg", "tau_eq", "tau_in", "sigma_dyn", "tau_dyn")
PSB = ("tflex", "nflex", "nfixed", "tlast", "logsfr_ratio_young", "logsfr_ratio_old",
       "logsfr_ratios", "mass", "agebins")  # fmt: skip


def make_model(name, z, floor):
    """Return model ``name`` of MODELS, with the UberSED mock parameters but no broad lines."""
    params = {k: v for k, v in ubersed_params(z, floor).items() if "broad" not in k}
    if name == "stochastic":
        return HyperSpecModel(adjust_stochastic_params(params))

    template = copy.deepcopy(TemplateLibrary["continuity_psb_sfh"])
    params = {k: v for k, v in params.items() if k not in HYPERS} | {k: template[k] for k in PSB}

    # the template's bins, ending at the age of the universe at z
    tflex, nflex = 1e9 * template["tflex"]["init"], template["nflex"]["init"]
    flexible = np.linspace(0.4e9, tflex, nflex)
    fixed = np.linspace(tflex, 1e9 * universe_age_gyr(z), template["nfixed"]["init"] + 1)[1:]
    edges = np.log10(np.r_[1.0, 0.2e9, flexible, fixed])
    params["agebins"]["init"] = np.column_stack([edges[:-1], edges[1:]])
    return SpecModel(params)


@cache
def build(name):
    """Return ([observation], model, source) of model ``name``. Each process builds it once."""
    s = deredden(load_spectrum(TID), EBV)
    r = load_resolution_npz(OUT / "resolution_matrix.npz")

    sps = seds._get_sps()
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
    return [obs], make_model(name, z, library_sigma_floor(sps, *seds.REST_WINDOW)), sps


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("run", "predict"))
    p.add_argument("--model", choices=MODELS, required=True)
    add_worker_options(p)
    args = p.parse_args()
    options = dict(n_max_steps=300, save_every=2) if args.action == "run" else {}
    action = partial({"run": run, "predict": predict}[args.action], partial(build, args.model),
                     OUT / args.model / "fit.h5", **options)  # fmt: skip
    run_on_workers(action, args.cache, args.workers, args.mpi)
