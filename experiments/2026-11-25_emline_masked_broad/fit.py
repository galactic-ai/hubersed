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
import multiprocessing as mp
from functools import cache, partial

import astropy.units as u
import numpy as np
from jax._src.xla_bridge import backends_are_initialized
from prospect.fitting import fit_model
from prospect.io.read_results import results_from
from prospect.io.write_results import write_hdf5
from prospect.models.priors import LogUniform, TopHat
from prospect.models.sedmodel import HyperSpecModel
from prospect.observation import ResolutionMatrixSpectrum

from hubersed.conversion import DESI_FLAM, ivar_to_maggies, to_maggies
from hubersed.fitting.node_pool import NodePool, serve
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
from hubersed.sps.ssp_cache import load_ssp_cache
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
    p.add_argument("--step", type=int, choices=sorted(STEMS), default=9)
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
