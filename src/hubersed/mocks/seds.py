"""Make baseline or UberSED mock DESI spectra and write them to one h5 file.

Each mock draws its parameters from ``hubersed.mocks.priors.baseline_params`` or ``ubersed_params``
with its own generator, seeded with ``[seed, index]``. A baseline mock takes the median DESI
resolution matrix. An UberSED mock takes the DR1 coadd R of a bank row drawn with the generator
seeded ``[seed, index, 1]``, the broad line columns of ``build_columns`` and the C3K ER
library; its flux is zero where the borrowed target had no data. The h5 holds the fluxes in maggies
on the DESI grid, theta with its labels, the redshifts, the nebular line luminosities and, for
UberSED, the bank rows. ``write_mock_seds`` sets up FSPS once and, given a file of saved SSP slots
(``hubersed.sps.ssp_cache``), loads every slot and releases the spectral library. The workers are
forked from it after that and share this state, so none of them runs the FSPS setup. The command
line entry point is ``scripts/make_model_seds.py``.
"""

import hashlib
import multiprocessing as mp
import os
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import cache
from pathlib import Path

import h5py
import numpy as np
from jax._src.xla_bridge import backends_are_initialized
from prospect.models.sedmodel import HyperSpecModel
from prospect.models.templates import adjust_stochastic_params
from prospect.observation import ResolutionMatrixSpectrum, Spectrum
from prospect.observation.resolution import banded_to_csr
from tqdm.auto import tqdm

from hubersed.mocks.priors import Z_RANGE, baseline_params, population_broad_ew, ubersed_params
from hubersed.sps.config import library_sigma_floor
from hubersed.sps.line_columns import build_columns
from hubersed.sps.lsf import DESI_WAV, build_desi_resolution_matrix
from hubersed.sps.ssp_cache import load_ssp_cache

# Rest-frame range of the UberSED fitted pixels, inside the 12.7 km/s window of C3K ER.
REST_WINDOW = (3320.0, 9000.0)  # Angstrom

# per-worker state, populated by _init_worker(). Never touched at module level.
_S = {}


def _setup_process():
    """Hide RuntimeWarnings from zero inverse variance and run numerics on one thread.

    Called by ``write_mock_seds`` before it forks the workers, which inherit these settings.
    Importing this module changes nothing process wide. numpy reads the thread variables when it
    loads its BLAS library, so they must also be exported before Python starts.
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


def draw_params(index, seed, z=None, sigma_floor=None, pop_ew=False):
    """Return the parameters of mock ``index`` with every free value drawn from its prior.

    The generator is seeded with ``[seed, index]``, so each mock gets the same draw whatever the
    number of workers or the order they finish in. It draws z first, then each free parameter in
    name order, then logsfr_ratios from the normal prior the hyperparameters set. A given z
    replaces the drawn one; the draw is still made, so the random stream is the same. The prior is
    ``baseline_params``, or ``ubersed_params`` with ``sigma_floor`` when that is given. With
    ``pop_ew`` the broad EWs are then redrawn from ``population_broad_ew`` with a generator seeded
    ``[seed, index, 2]``, so every other value matches the mock drawn without it.
    """
    rng = np.random.default_rng([seed, index])
    z_drawn = rng.uniform(*Z_RANGE)
    z = z_drawn if z is None else z
    params = baseline_params(z) if sigma_floor is None else ubersed_params(z, sigma_floor)
    for name in sorted(params):
        p = params[name]
        if p.get("isfree") and name != "logsfr_ratios":
            p["init"] = float(p["prior"].unit_transform(rng.uniform()))
    if pop_ew:
        for name, ew in population_broad_ew(np.random.default_rng([seed, index, 2])).items():
            params[name]["init"] = ew
    params = adjust_stochastic_params(params)
    prior = params["logsfr_ratios"]["prior"]
    params["logsfr_ratios"]["init"] = rng.multivariate_normal(prior.loc, prior.scale)
    return params


@cache
def _get_sps():
    """Build the Cue stellar and nebular source once per process."""
    from prospect.sources import NebStepBasis

    return NebStepBasis()


def _ssp_population():
    """Set up FSPS with the SSP inputs ``NebStepBasis`` uses, without Cue and so without JAX.

    A worker forked after this builds its source on the inherited FSPS state and SSP slots.
    """
    import fsps

    sp = fsps.StellarPopulation(zcontinuous=1)
    for k in ("add_igm_absorption", "add_dust_emission", "add_neb_emission", "nebemlineinspec"):
        sp.params[k] = False  # as NebStepBasis sets them
    sp.params["sfh"] = 0
    return sp


@cache
def _get_resolution_matrix():
    """Build the median DESI resolution matrix once per process."""
    return build_desi_resolution_matrix(DESI_WAV)


@cache
def _load_bank(bank_file):
    """Read the R bank once per process. Workers forked after it share the arrays.

    Returns the bank R, its empty columns and the pixels whose R row sums to at least 0.5 (the limit
    of the fork's ``check_rows``).
    """
    with np.load(bank_file) as bank:
        res, empty = bank["res"], bank["empty"]
    full_rows = np.array([banded_to_csr(r.astype(float)).sum(axis=1).A1 >= 0.5 for r in res])
    return res, empty, full_rows


@cache
def _get_bank(bank_file):
    """Set up the UberSED model once per process.

    Returns the sigma_smooth floor, the three arrays of ``_load_bank`` and the broad line columns.
    Raises if the library is not (mist, c3k_er).
    """
    sps = _get_sps()
    libraries = tuple(np.char.decode(np.asarray(sps.ssp.libraries[:2], "S")).tolist())
    if libraries != ("mist", "c3k_er"):
        raise RuntimeError(f"UberSED mocks need the (mist, c3k_er) libraries, not {libraries}")

    floor = library_sigma_floor(sps, *REST_WINDOW)
    names = HyperSpecModel(ubersed_params(Z_RANGE[0], floor)).emline_info["name"]
    columns = build_columns(names)
    return (floor, *_load_bank(bank_file), columns)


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


def one_mock(index, seed, z=None, bank_file=None, pop_ew=False):
    """Return the model of mock ``index`` after its prediction, its DESI-grid flux and bank row.

    A baseline mock takes no bank and gets row -1. ``pop_ew`` goes to ``draw_params`` for an
    UberSED mock.
    """
    if bank_file is None:
        model = HyperSpecModel(configuration=draw_params(index, seed, z))
        # sigma_smooth applied by Prospector; lines injected because obs carries flux
        preds, _ = model.predict(model.theta, [make_obs()], sps=_get_sps())
        # The DESI LSF is applied here because MILES is coarser than DESI, which
        # prospect's own obs.resolution path refuses.
        return model, _get_resolution_matrix().dot(preds[0]), -1

    floor, res, empty, full_rows, columns = _get_bank(bank_file)
    model = HyperSpecModel(draw_params(index, seed, z, floor, pop_ew), line_columns=columns)
    row = int(np.random.default_rng([seed, index, 1]).integers(len(res)))
    rest = DESI_WAV / (1 + float(model.params["zred"][0]))
    obs = ResolutionMatrixSpectrum(
        wavelength=np.asarray(DESI_WAV, dtype=np.float64),
        resolution_matrix=np.asarray(res[row], dtype=np.float64),
        flux=np.zeros(DESI_WAV.size),
        uncertainty=np.ones(DESI_WAV.size),
        mask=full_rows[row] & (rest >= REST_WINDOW[0]) & (rest <= REST_WINDOW[1]),
    )
    obs.rectify()
    preds, _ = model.predict(model.theta, [obs], sps=_get_sps())
    return model, np.where(empty[row], 0.0, preds[0]), row


def _init_worker(seed, z=None, counter=None, bank_file=None, pop_ew=False):
    """Set up a forked worker and store the seed, the given redshifts, the bank file and ``pop_ew``.

    Given a shared ``counter``, the worker first pins itself to a core of its own where the platform
    allows it. XLA sizes its thread pools to the cores a process may use, so many unpinned workers on
    a large node run out of threads. The worker then builds its source, which starts JAX and reuses
    the FSPS setup and SSP slots of the parent.
    """
    if counter is not None and hasattr(os, "sched_setaffinity"):
        with counter.get_lock():
            k = counter.value
            counter.value += 1
        cores = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cores[k % len(cores)]})
    _get_sps()
    _S["seed"], _S["z"], _S["bank_file"], _S["pop_ew"] = seed, z, bank_file, pop_ew


def mock_info():
    """Return the theta labels and the nebular line wavelengths of the mocks, from mock 0."""
    z = _S["z"]
    model, _, _ = one_mock(
        0, _S["seed"], None if z is None else z[0], _S["bank_file"], _S["pop_ew"]
    )
    return model.theta_labels(), np.asarray(model._eline_wave, float)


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
    bank_row : np.ndarray
        Bank row of each mock, -1 for baseline mocks.
    """
    z = _S["z"]
    mocks = [
        one_mock(i, _S["seed"], None if z is None else z[i], _S["bank_file"], _S["pop_ew"])
        for i in range(start, stop)
    ]
    flux = np.array([spec for _, spec, _ in mocks], dtype=np.float32)
    theta = np.array([model.theta for model, _, _ in mocks])
    z = np.array([float(model.params["zred"][0]) for model, _, _ in mocks])
    line_lum = np.array([model._eline_lum for model, _, _ in mocks], dtype=np.float32)
    bank_row = np.array([row for _, _, row in mocks], dtype=np.int32)
    return start, stop, flux, theta, z, line_lum, bank_row


def write_mock_seds(
    out_file,
    n,
    seed,
    workers=8,
    chunk_size=500,
    z=None,
    bank_file=None,
    ssp_cache=None,
    pop_ew=False,
):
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
    bank_file : str or pathlib.Path, optional
        npz of DR1 coadd resolution matrices from ``scripts/make_resolution_bank.py``. Given, the
        mocks are UberSED mocks; otherwise baseline mocks.
    ssp_cache : str or pathlib.Path, optional
        File of every saved SSP slot from ``hubersed.sps.ssp_cache.save_ssp_cache`` for this FSPS
        build. Given, it is loaded once and the spectral library is released before the workers are
        forked; otherwise each worker builds its slots on first use.
    pop_ew : bool, optional
        Draw the broad EWs of UberSED mocks from ``population_broad_ew``. Needs ``bank_file``.

    Returns
    -------
    pathlib.Path
        The file written.
    """
    if z is not None and len(z) != n:
        raise ValueError(f"z has {len(z)} values for {n} mocks")
    if pop_ew and bank_file is None:
        raise ValueError("pop_ew is for UberSED mocks and needs bank_file")
    _setup_process()
    sp = _ssp_population()
    if ssp_cache is not None:
        load_ssp_cache(sp, ssp_cache, free_speclib=True)
    if bank_file is not None:
        _load_bank(bank_file)
    # A forked child can deadlock once JAX runs a backend, so Cue may start JAX only in the workers.
    # backends_are_initialized is private, but the public calls start a backend themselves.
    if backends_are_initialized():
        raise RuntimeError("a JAX backend started before the workers were forked")

    blocks = [(s, min(s + chunk_size, n)) for s in range(0, n, chunk_size)]
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(
        workers, ctx, _init_worker, (seed, z, ctx.Value("i", 0), bank_file, pop_ew)
    ) as ex:
        # The first submit forks every worker, before the executor, tqdm or h5py add a thread.
        info = ex.submit(mock_info)
        futures = [ex.submit(worker_block, s, e) for s, e in blocks]
        labels, line_wave = info.result()
        with h5py.File(out_file, "w") as hf, tqdm(total=n, desc="spectra") as bar:
            hf.attrs.update(seed=seed, sample_size=n, sfh_mean="zero", theta_labels=labels)
            hf.attrs["z_given"] = z is not None
            if ssp_cache is not None:
                hf.attrs["ssp_cache"] = str(ssp_cache)
            hf.create_dataset("wavelength", data=DESI_WAV, compression="gzip")
            hf.create_dataset("line_wave", data=line_wave)
            flux = hf.create_dataset("fluxes", (n, DESI_WAV.size), np.float32, compression="gzip")
            theta = hf.create_dataset("priors/theta", (n, len(labels)), np.float64)
            zs = hf.create_dataset("priors/redshifts", (n,), np.float64)
            lum = hf.create_dataset(
                "priors/line_lum", (n, line_wave.size), np.float32, compression="gzip"
            )
            if bank_file is not None:
                hf.attrs.update(
                    prior="ubersed_pop" if pop_ew else "ubersed", bank_file=str(bank_file)
                )
                hf.attrs["bank_md5"] = hashlib.md5(Path(bank_file).read_bytes()).hexdigest()
                rows = hf.create_dataset("priors/bank_row", (n,), np.int32)
            for fut in as_completed(futures):
                start, stop, *out, bank_row = fut.result()
                flux[start:stop], theta[start:stop], zs[start:stop], lum[start:stop] = out
                if bank_file is not None:
                    rows[start:stop] = bank_row
                bar.update(stop - start)

    print(f"Saved {n} {'UberSED' if bank_file else 'baseline'} mocks to {out_file}")
    return Path(out_file)
