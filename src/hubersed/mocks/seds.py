"""Make baseline mock DESI spectra and write them to one h5 file.

Each mock draws its parameters from ``hubersed.mocks.priors.baseline_params`` with its own
generator, seeded with ``[seed, index]``. The h5 holds the fluxes in maggies on the DESI grid,
theta with its labels, the redshifts and the nebular line luminosities. The command line entry
point is ``scripts/make_model_seds.py``.
"""

import multiprocessing as mp
import os
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import cache
from pathlib import Path

import h5py
import numpy as np
from prospect.models.sedmodel import HyperSpecModel
from prospect.models.templates import adjust_stochastic_params
from prospect.observation import Spectrum
from tqdm.auto import tqdm

from hubersed.mocks.priors import Z_RANGE, baseline_params
from hubersed.sps.lsf import DESI_WAV, build_desi_resolution_matrix

# per-worker state, populated by _init_worker(). Never touched at module level.
_S = {}


def _setup_process():
    """Hide RuntimeWarnings from zero inverse variance and run numerics on one thread.

    Called by ``write_mock_seds`` before the worker pool starts, so the spawned workers inherit the
    thread settings, and by each worker. Importing this module changes nothing process wide.
    """
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    # One thread per process for numpy and for JAX in Cue, to avoid oversubscription across workers.
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=1")


def draw_params(index, seed, z=None):
    """Return the parameters of mock ``index`` with every free value drawn from its prior.

    The generator is seeded with ``[seed, index]``, so each mock gets the same draw whatever the
    number of workers or the order they finish in. It draws z first, then each free parameter in
    name order, then logsfr_ratios from the normal prior the hyperparameters set. A given z
    replaces the drawn one; the draw is still made, so the random stream is the same.
    """
    rng = np.random.default_rng([seed, index])
    z_drawn = rng.uniform(*Z_RANGE)
    params = baseline_params(z_drawn if z is None else z)
    for name in sorted(params):
        p = params[name]
        if p.get("isfree") and name != "logsfr_ratios":
            p["init"] = float(p["prior"].unit_transform(rng.uniform()))
    params = adjust_stochastic_params(params)
    prior = params["logsfr_ratios"]["prior"]
    params["logsfr_ratios"]["init"] = rng.multivariate_normal(prior.loc, prior.scale)
    return params


@cache
def _get_sps():
    """Build the Cue stellar and nebular source once per process."""
    from prospect.sources import NebStepBasis

    return NebStepBasis()


@cache
def _get_resolution_matrix():
    """Build the median DESI resolution matrix once per process."""
    return build_desi_resolution_matrix(DESI_WAV)


def make_obs():
    """Return a placeholder prospector Spectrum on the DESI grid with unit flux and errors."""
    n_wave = DESI_WAV.size
    obs = Spectrum(
        wavelength=np.asarray(DESI_WAV, dtype=np.float64),
        flux=np.ones(n_wave, dtype=np.float64),
        uncertainty=np.ones(n_wave, dtype=np.float64),
        mask=np.ones(n_wave, dtype=bool),
    )
    obs.rectify()
    return obs


def one_mock(index, seed, z=None):
    """Return the model of mock ``index`` after its prediction, and its flux on the DESI grid."""
    model = HyperSpecModel(configuration=draw_params(index, seed, z))
    # sigma_smooth applied by Prospector; lines injected because obs carries flux
    preds, _ = model.predict(model.theta, [make_obs()], sps=_get_sps())
    # The DESI LSF is applied here because MILES is coarser than DESI, which
    # prospect's own obs.resolution path refuses.
    return model, _get_resolution_matrix().dot(preds[0])


def _init_worker(seed, z=None, counter=None):
    """Set up this process and store the seed and the given redshifts in its ``_S``.

    Given a shared ``counter``, the worker also pins itself to a core of its own where the
    platform allows it. XLA sizes its thread pools to the cores a process may use, so many
    unpinned workers on a large node run out of threads.
    """
    _setup_process()
    if counter is not None and hasattr(os, "sched_setaffinity"):
        with counter.get_lock():
            k = counter.value
            counter.value += 1
        cores = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cores[k % len(cores)]})
    _S["seed"], _S["z"] = seed, z


def worker_block(start, stop):
    """Compute mocks ``start`` to ``stop`` in this process.

    Returns
    -------
    start, stop : int
        The block's rows.
    flux : np.ndarray
        Fluxes in maggies on the DESI grid, float32.
    theta : np.ndarray
        Free parameter values in the order of ``theta_labels``.
    z : np.ndarray
        Redshifts.
    line_lum : np.ndarray
        Dust attenuated nebular line luminosities in erg/s, float32.
    """
    z = _S["z"]
    rows = [one_mock(i, _S["seed"], None if z is None else z[i]) for i in range(start, stop)]
    flux = np.array([spec for _, spec in rows], dtype=np.float32)
    theta = np.array([model.theta for model, _ in rows])
    z = np.array([float(model.params["zred"][0]) for model, _ in rows])
    line_lum = np.array([model._eline_lum for model, _ in rows], dtype=np.float32)
    return start, stop, flux, theta, z, line_lum


def write_mock_seds(out_file, n, seed, workers=8, chunk_size=500, z=None):
    """Compute every mock in worker processes and write the h5 file.

    Parameters
    ----------
    out_file : str or pathlib.Path
        Output h5. It is overwritten.
    n : int
        Number of mocks.
    seed : int
        Seed of the per-mock generators.
    workers : int, optional
        Number of worker processes.
    chunk_size : int, optional
        Mocks per task.
    z : numpy.ndarray, optional
        Redshift of each mock, length n. By default each mock draws z uniformly in Z_RANGE.

    Returns
    -------
    pathlib.Path
        The file written.
    """
    if z is not None and len(z) != n:
        raise ValueError(f"z has {len(z)} values for {n} mocks")
    _setup_process()
    _init_worker(seed, z)
    model, _ = one_mock(0, seed, None if z is None else z[0])  # labels and line wavelengths
    labels = model.theta_labels()
    n_wave, n_lines = DESI_WAV.size, len(model._eline_wave)

    with h5py.File(out_file, "w") as hf:
        hf.attrs.update(seed=seed, sample_size=n, sfh_mean="zero", theta_labels=labels)
        hf.attrs["z_given"] = z is not None
        hf.create_dataset("wavelength", data=DESI_WAV, compression="gzip")
        hf.create_dataset("line_wave", data=np.asarray(model._eline_wave, float))
        flux = hf.create_dataset("fluxes", (n, n_wave), np.float32, compression="gzip")
        theta = hf.create_dataset("priors/theta", (n, len(labels)), np.float64)
        zs = hf.create_dataset("priors/redshifts", (n,), np.float64)
        lum = hf.create_dataset("priors/line_lum", (n, n_lines), np.float32, compression="gzip")

        blocks = [(s, min(s + chunk_size, n)) for s in range(0, n, chunk_size)]
        # spawn, not fork. A forked child can deadlock in JAX, which Cue uses.
        ctx = mp.get_context("spawn")
        with (
            ProcessPoolExecutor(workers, ctx, _init_worker, (seed, z, ctx.Value("i", 0))) as ex,
            tqdm(total=n, desc="spectra") as bar,
        ):
            for fut in as_completed([ex.submit(worker_block, s, e) for s, e in blocks]):
                start, stop, *out = fut.result()
                flux[start:stop], theta[start:stop], zs[start:stop], lum[start:stop] = out
                bar.update(stop - start)

    print(f"Saved {n} baseline mocks to {out_file}")
    return Path(out_file)
