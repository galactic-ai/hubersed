"""Ladder steps 1-4 of 39627770174637084, before the masked lines and the sampled broad line EWs.

The steps are MILES, C3K HR, C3K ER with the median LSF and C3K ER with the DR1 resolution matrix.
2026-11-25_emline_masked_broad fits the later steps. Prospector runs pocoMC. The workers of the node
share one set of SSPs.

COMMAND: from the repository root, on one node with the step's python-fsps build on PYTHONPATH,
``SPS_HOME=<fsps> .venv/bin/python experiments/2026-11-07_emline_ladder_39627770174637084/fit.py run
--step 4 --cache <ssp_cache.npz>``. Use ``predict`` after the fit. A rerun resumes from the newest
state. On several nodes, launch one ``python -m mpi4py fit.py run --mpi`` per node.
OUTPUT: results/2026-11-07_emline_ladder_39627770174637084/<STEMS[step]>/ (pmc_<i>.state, .h5,
predict.npz).
"""

import argparse
import importlib.util
import multiprocessing as mp
from functools import cache, partial

import astropy.units as u
import numpy as np
from jax._src.xla_bridge import backends_are_initialized
from prospect.fitting import fit_model
from prospect.io.read_results import results_from
from prospect.io.write_results import write_hdf5
from prospect.models.priors import LogUniform
from prospect.models.sedmodel import HyperSpecModel
from prospect.observation import ResolutionMatrixSpectrum

from hubersed.conversion import ivar_to_maggies, to_maggies
from hubersed.fitting.map_fits import LSF
from hubersed.fitting.node_pool import NodePool, serve
from hubersed.io.desi import load_resolution_npz, load_spectrum
from hubersed.mocks import seds
from hubersed.paths import PATHS
from hubersed.sps.config import build_continuum_model, build_full_cue_model, library_sigma_floor
from hubersed.sps.parameter_file import WAVE_OBS, build_obs
from hubersed.sps.ssp_cache import load_ssp_cache
from hubersed.sps.utils import universe_age_gyr

TID = 39627770174637084
RES = PATHS["RESULTS"]
OUT = RES / "2026-11-07_emline_ladder_39627770174637084"
MATRIX = RES / "2026-10-09_nautilus_c3k_er_broadline" / str(TID) / "resolution_matrix.npz"
STEMS = {
    1: "step1_dr1_miles_zeroed_cue_neff1024",
    2: "step2_dr1_c3khr_degraded_cue_neff1024",
    3: "step3_dr1_median_cue_neff1024",
    4: "step4_dr1_rmatrix_cue_neff1024",
}


def make_params(z, floor):
    """Return the Cue model parameters with ``floor`` as the lowest sigma_smooth in km/s."""
    cont_model, cont_params = build_continuum_model(z, sigma_floor=floor)
    _, params = build_full_cue_model(cont_params, cont_model.theta, cont_model)
    params["tau_in"].update(isfree=False, init=universe_age_gyr(z))
    params["sigma_reg"].update(prior=LogUniform(mini=0.1, maxi=3.0))
    params["tau_eq"].update(init=0.1, prior=LogUniform(mini=0.01, maxi=1.0))
    params["sigma_dyn"].update(init=0.05, prior=LogUniform(mini=0.01, maxi=1.0))
    params["tau_dyn"].update(init=0.005, prior=LogUniform(mini=0.001, maxi=0.02))
    return params


def build_library_step(step):
    """Return ([observation], model, source) of step 1 or 2 with the 2026-10-08 data code."""
    path = PATHS["ROOT"] / "experiments" / "2026-10-08_continuum_outlier" / "fit.py"
    spec = importlib.util.spec_from_file_location("fit_1008", path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    lib, window = {1: ("miles", "miles"), 2: ("c3k_hr", "full")}[step]
    sps = old.make_sps(nebular=True, degrade=step == 2)
    assert sps.ssp.libraries[1] == lib.encode(), sps.ssp.libraries
    z, flux, unc, good, target_kms = old.load_data(TID, lib, window, degrade=step == 2)
    if step == 1:
        params = make_params(z, floor=10.0)
    else:
        params = make_params(z, library_sigma_floor(sps, *old.TARGETS[lib]["window"]))
        params["afe"] = dict(N=1, isfree=False, init=0.0)
    obs = old.make_obs(z, np.where(good, flux, 0.0), unc, good, target_kms, sps)
    return obs, HyperSpecModel(params), sps


@cache
def build(step=4):
    """Return ([observation], model, source) of ``step``. Each process builds it once."""
    if step in (1, 2):
        return build_library_step(step)
    sps = seds._get_sps()
    assert sps.ssp.libraries[1] == b"c3k_er", sps.ssp.libraries
    s = load_spectrum(TID)
    z = float(s.redshift.value)
    r = load_resolution_npz(MATRIX)
    assert np.allclose(r["wave"], WAVE_OBS, rtol=0, atol=1e-3), "R grid differs from WAVE_OBS"
    rest = WAVE_OBS / (1 + z)
    flux = to_maggies(WAVE_OBS * u.AA, s.flux).value
    ivar = ivar_to_maggies(WAVE_OBS * u.AA, s.uncertainty.quantity).value
    good = np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)
    good &= (rest >= seds.REST_WINDOW[0]) & (rest < seds.REST_WINDOW[1])
    flux = np.where(good, flux, 0.0)
    unc = np.where(good, 1 / np.sqrt(np.where(good, ivar, 1.0)), np.inf)

    model = HyperSpecModel(make_params(z, library_sigma_floor(sps, *seds.REST_WINDOW)))
    if step == 3:
        return build_obs(flux, unc, good, resolution=LSF, wavelength=WAVE_OBS), model, sps
    obs = ResolutionMatrixSpectrum(
        wavelength=r["wave"], resolution_matrix=r["res"], flux=flux, uncertainty=unc, mask=good
    )
    obs.rectify()
    return [obs], model, sps


def run(pool, step):
    """Run or resume pocoMC through prospector and write the result."""
    observations, model, _ = build(step)
    folder = OUT / STEMS[step]
    folder.mkdir(parents=True, exist_ok=True)
    states = folder.glob("pmc_[0-9]*.state")
    resume = max(states, key=lambda p: int(p.stem.split("_")[1]), default=None)
    print(f"{model.ndim} parameters, resume from {resume}", flush=True)
    settings = dict(
        nested_sampler="pocomc",
        nested_target_n_effective=4096,
        n_effective=1024,
        n_active=512,
        n_max_steps=300,
        n_evidence=4096,
        random_state=0,
        save_every=2,
        output_dir=str(folder),
        output_label="pmc",
        pytorch_threads=16,  # the flow trains in the parent while the workers wait
    )
    sampling = fit_model(
        observations,
        model,
        None,
        likelihood_builder=partial(build, step),
        pool=pool,
        resume_state_path=resume,
        **settings,
    )["sampling"]
    write_hdf5(str(folder / f"{STEMS[step]}.h5"), settings, model, observations, sampling, None)


def predict_one(step, theta):
    """Return the model spectrum at ``theta``."""
    observations, model, sps = build(step)
    return np.asarray(model.predict(theta, observations, sps=sps)[0][0])


def predict(pool, step):
    """Write the data, the best fit and the percentiles of 100 posterior draws to predict.npz."""
    folder = OUT / STEMS[step]
    res, _, _ = results_from(str(folder / f"{STEMS[step]}.h5"))
    chain, weights, lnlike = res["unstructured_chain"], res["weights"], res["lnlike"]
    best = int(np.argmax(lnlike))
    draws = np.random.default_rng(0).choice(len(chain), 100, p=weights / weights.sum())
    spec = np.array(pool.map(partial(predict_one, step), [chain[best], *chain[draws]]))
    (obs,), model, _ = build(step)
    p16, p50, p84 = np.percentile(spec[1:], (16, 50, 84), axis=0)
    chi = np.where(obs.mask, (obs.flux - spec[0]) / obs.uncertainty, np.nan)
    np.savez(
        folder / "predict.npz",
        wave=obs.wavelength,
        flux=obs.flux,
        unc=obs.uncertainty,
        mask=obs.mask,
        labels=model.theta_labels(),
        theta_ml=chain[best],
        lnlike_ml=lnlike[best],
        spec_ml=spec[0],
        spec_p16=p16,
        spec_p50=p50,
        spec_p84=p84,
        chi_ml=chi,
        chi2_ml=np.nansum(chi**2),
        n_pix=obs.mask.sum(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("action", choices=("run", "predict"))
    p.add_argument("--step", type=int, choices=sorted(STEMS), default=4)
    p.add_argument("--cache", required=True, help="SSP cache npz of this FSPS build")
    p.add_argument("--workers", type=int, default=124, help="workers per node")
    p.add_argument("--mpi", action="store_true", help="one MPI process per node")
    args = p.parse_args()
    action = partial({"run": run, "predict": predict}[args.action], step=args.step)
    seds._setup_process()
    sp = seds._ssp_population()  # kept for the life of the pool, as write_mock_seds does
    load_ssp_cache(sp, args.cache, free_speclib=True)
    assert not backends_are_initialized(), "a JAX backend started before the workers were forked"
    ctx = mp.get_context("fork")
    with ctx.Pool(args.workers, seds._init_worker, (0, None, ctx.Value("i", 0))) as pool:
        if not args.mpi:
            action(pool)
            raise SystemExit
        from mpi4py import MPI  # starts MPI, so only after the fork

        if MPI.COMM_WORLD.rank > 0:
            serve(MPI.COMM_WORLD, pool)
        else:
            nodes = NodePool(MPI.COMM_WORLD, pool)
            action(nodes)
            nodes.close()
