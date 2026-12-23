"""pocoMC fits through prospector, on forked workers that share one set of SSPs.

A fit script passes ``build``, which returns ([observation], model, source). Every worker calls it for
each likelihood, so it must cache its result.
"""

import multiprocessing as mp
import os
from functools import partial

import dill
import numpy as np
from astropy.table import Table
from jax._src.xla_bridge import backends_are_initialized
from prospect.fitting import fit_model
from prospect.io.read_results import results_from
from prospect.io.write_results import write_hdf5
from prospect.plotting.sfh import nonpar_recent_sfr, ratios_to_sfrs, sfh_to_cmf

from hubersed.fitting.node_pool import NodePool, serve
from hubersed.mocks import seds
from hubersed.sps.ssp_cache import load_ssp_cache


def run(build, h5, pool, **options):
    """Run pocoMC, or resume it from the newest state next to ``h5``, and write ``h5``.

    ``options`` are passed on to prospector's ``fit_model`` and replace the settings here.
    """
    observations, model, _ = build()
    h5.parent.mkdir(parents=True, exist_ok=True)
    states = h5.parent.glob("pmc_[0-9]*.state")
    resume = max(states, key=lambda p: int(p.stem.split("_")[1]), default=None)
    print(f"{h5}: {model.ndim} parameters, resume from {resume}", flush=True)
    settings = dict(
        nested_sampler="pocomc",
        nested_target_n_effective=4096,
        n_effective=1024,
        n_active=512,
        n_evidence=4096,
        random_state=0,
        output_dir=str(h5.parent),
        output_label="pmc",
        pytorch_threads=16,  # the flow trains in the parent while the workers wait
    )
    settings.update(options)
    sampling = fit_model(
        observations,
        model,
        None,
        likelihood_builder=build,
        pool=pool,
        resume_state_path=resume,
        **settings,
    )["sampling"]
    write_hdf5(str(h5), settings, model, observations, sampling, None)


def model_prediction(build, theta):
    """Return the model spectrum at ``theta`` and its ratio of surviving to formed stellar mass."""
    observations, model, sps = build()
    (spec,), mfrac = model.predict(theta, observations, sps=sps)
    return np.asarray(spec), float(np.squeeze(mfrac))


def predict(build, h5, pool):
    """Write predict.npz next to ``h5`` from the best fit and 1000 posterior draws.

    It holds the data, the best fit, the percentiles of the spectra of the draws, and the chain index
    and surviving mass fraction of each draw.
    """
    res, _, _ = results_from(str(h5))
    chain, weights, lnlike = res["unstructured_chain"], res["weights"], res["lnlike"]
    best = int(np.argmax(lnlike))
    draws = np.random.default_rng(0).choice(len(chain), 1000, p=weights / weights.sum())
    spec, mfrac = zip(
        *pool.map(partial(model_prediction, build), [chain[best], *chain[draws]]), strict=True
    )
    (obs,), model, _ = build()
    p16, p50, p84 = np.percentile(spec[1:], (16, 50, 84), axis=0)
    chi = np.where(obs.mask, (obs.flux - spec[0]) / obs.uncertainty, np.nan)
    np.savez(
        h5.with_name("predict.npz"),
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
        draws=draws,
        mfrac=mfrac[1:],
    )


def load_fit(folder):
    """Return the results of one finished fit from the files of ``run`` and ``predict``.

    Parameters
    ----------
    folder : pathlib.Path
        Holds fit.h5, pmc_final.state and predict.npz.

    Returns
    -------
    pred : dict
        The arrays of predict.npz.
    logz : tuple of float
        The log evidence and its error.
    draws : astropy.table.Table
        The free parameters of the 1000 draws of ``predict``, with the log surviving mass
        (``logmass_surv``), the lookback time of half the formed mass in Gyr (``t50``) and the log
        sSFR in 1/yr over 10 Myr (``log_ssfr10``).
    ssfr : tuple of np.ndarray
        The age bin edges in Gyr, and the sSFR in 1/yr of every draw and bin.
    """
    pred = dict(np.load(folder / "predict.npz", allow_pickle=True))
    state = dill.loads((folder / "pmc_final.state").read_bytes())
    res, _, _ = results_from(str(folder / "fit.h5"))

    chain = res["unstructured_chain"][pred["draws"]]
    draws = Table(chain, names=pred["labels"].tolist())
    ratios = chain[:, [name.startswith("logsfr_ratios") for name in draws.colnames]]
    draws["logmass_surv"] = draws["logmass"] + np.log10(pred["mfrac"])

    # the SFR is constant inside an age bin, as in FastStepBasis
    logmass, agebins = draws["logmass"].data, np.array(res["model_params"]["agebins"])
    sfr = np.array([ratios_to_sfrs(m, r, agebins) for m, r in zip(logmass, ratios, strict=True)])
    ages, cmf = sfh_to_cmf(sfr, agebins)
    draws["t50"] = [np.interp(0.5, c[::-1], ages[::-1]) for c in cmf]
    sfr10 = nonpar_recent_sfr(logmass, ratios, agebins, sfr_period=0.01)
    draws["log_ssfr10"] = np.log10(sfr10) - draws["logmass_surv"]
    edges = 10 ** np.append(agebins[:, 0], agebins[-1, 1]) / 1e9
    ssfr = sfr / 10 ** draws["logmass_surv"].data[:, None]
    return pred, (float(state["logz"]), float(state["logz_err"])), draws, (edges, ssfr)


def add_worker_options(parser):
    """Add the options of ``run_on_workers`` to ``parser``."""
    parser.add_argument("--cache", required=True, help="SSP cache npz of this FSPS build")
    parser.add_argument("--workers", type=int, default=124, help="workers per node")
    parser.add_argument("--mpi", action="store_true", help="one MPI process per node")


def run_on_workers(action, cache, workers, mpi):
    """Load the SSPs of ``cache``, fork the workers and call ``action(pool)``.

    With ``mpi`` each node forks its own workers, and only rank 0 calls ``action``. Start Python with
    ``taskset -c 0``. JAX counts the cores at import and gives every worker that many compiler threads,
    which on a 128-core node reaches the limit on threads per user.
    """
    seds._setup_process()
    sp = seds._ssp_population()  # kept for the life of the pool, as write_mock_seds does
    load_ssp_cache(sp, cache, free_speclib=True)
    assert not backends_are_initialized(), "a JAX backend started before the workers were forked"
    if hasattr(os, "sched_setaffinity"):  # undo taskset, each worker then takes a core of its own
        os.sched_setaffinity(0, range(os.cpu_count()))
    ctx = mp.get_context("fork")
    with ctx.Pool(workers, seds._init_worker, (0, None, ctx.Value("i", 0))) as pool:
        if not mpi:
            action(pool)
            return
        from mpi4py import MPI  # starts MPI, so only after the fork

        if MPI.COMM_WORLD.rank > 0:
            serve(MPI.COMM_WORLD, pool)
        else:
            nodes = NodePool(MPI.COMM_WORLD, pool)
            action(nodes)
            nodes.close()
