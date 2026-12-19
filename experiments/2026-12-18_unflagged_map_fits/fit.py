"""MAP fits of DESI spectra with the SFH hyperparameters fixed, for the test of the UberSED flow.

Changes from 2026-12-17_ubersed_map_residuals: sigma_reg, tau_eq, sigma_dyn and tau_dyn are fixed at
the pocoMC best fit of a quiescent or an emission-line galaxy, Powell stops when it converges, and it
restarts once from its best point. A target with model ``stars`` takes the stars-only model of
2026-11-01_poco_repeats instead, to check the MAP against the pocoMC best fit.
``prep`` corrects for Milky Way dust. The step1 fits came before this and are not corrected.

COMMAND: ``sbatch experiments/2026-12-18_unflagged_map_fits/fits.slurm``, which runs ``prep`` (redshift,
flux, uncertainty and DR1 coadd R of each row of targets_<NAME>.tsv) and ``run``. A rerun fits only the
missing starts and keeps each finished first pass.
OUTPUT: results/2026-12-18_unflagged_map_fits/<NAME>/.
"""

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import cache
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.io import fits
from astropy.table import Table
from jax._src.xla_bridge import backends_are_initialized
from prospect.fitting import lnprobfn
from prospect.models.priors import TopHat
from prospect.models.sedmodel import HyperSpecModel
from prospect.models.templates import adjust_stochastic_params
from prospect.observation import ResolutionMatrixSpectrum
from prospect.observation.resolution import banded_to_csr

from hubersed.conversion import ivar_to_maggies, to_maggies
from hubersed.fitting.map_fits import AIR_LINES, map_fit
from hubersed.io.desi import deredden, load_spectrum
from hubersed.mocks import seds
from hubersed.mocks.priors import ubersed_params
from hubersed.paths import PATHS
from hubersed.sps.config import build_continuum_model, library_sigma_floor
from hubersed.sps.line_columns import MASK_LINES, build_columns, line_mask
from hubersed.sps.lsf import DESI_WAV, merged_resolution
from hubersed.sps.parameter_file import build_sps
from hubersed.sps.ssp_cache import load_ssp_cache
from hubersed.sps.utils import planck18_mass_shift

HERE = Path(__file__).resolve().parent
OUT = PATHS["RESULTS"] / HERE.name
# pocoMC best fits of 39633332836764152 (2026-11-01, step 3) and 39627770174637084 (2026-11-25, step 9)
HYPERS = {
    "quiescent": dict(sigma_reg=1.5433, tau_eq=0.3321, sigma_dyn=0.8346, tau_dyn=0.0013),
    "emission": dict(sigma_reg=0.4685, tau_eq=0.2418, sigma_dyn=0.6280, tau_dyn=0.0017),
}
POCO = PATHS["RESULTS"] / "2026-11-01_poco_repeats"
N_STARTS, JITTER, MAXFEV = 16, 0.1, 150_000
stars_sps = cache(lambda: build_sps(zero_library_resolution=False))


def prep(name, coadds):
    """Write inputs.npz with the redshift, flux and uncertainty in maggies and R of each target."""
    t = Table.read(HERE / f"targets_{name}.tsv", format="ascii.tab")
    cols = {k: [] for k in ("z", "flux", "unc", "res")}
    for tid, hpx in t["target_id", "healpix"].iterrows():
        with fits.open(coadds / str(hpx) / f"coadd-sv3-bright-{hpx}.fits", memmap=True) as hdul:
            (row,) = np.flatnonzero(hdul["FIBERMAP"].data["TARGETID"] == tid)
            cols["res"].append(merged_resolution(hdul, row))
            ebv = float(hdul["FIBERMAP"].data["EBV"][row])
        s = deredden(load_spectrum(int(tid)), ebv)
        flux = to_maggies(DESI_WAV * u.AA, s.flux).value
        ivar = ivar_to_maggies(DESI_WAV * u.AA, s.uncertainty.quantity).value
        good = np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)
        cols["z"].append(float(s.redshift.value))
        cols["flux"].append(np.where(good, flux, 0.0))
        cols["unc"].append(np.where(good, ivar, 0.0) ** -0.5)
    (OUT / name).mkdir(parents=True, exist_ok=True)
    ids = {k: np.array(t[k]) for k in ("target_id", "model")}
    np.savez(OUT / name / "inputs.npz", **ids, **{k: np.array(v) for k, v in cols.items()})


def setup(name, i, hypers):
    """Return the model, observation, source and strong-line pixels of target ``i``."""
    with np.load(OUT / name / "inputs.npz") as d:
        kind, z, flux, unc, res = (d[k][i] for k in ("model", "z", "flux", "unc", "res"))
    z = float(z)
    sps = seds._get_sps() if kind == "ubersed" else stars_sps()
    libraries = tuple(np.char.decode(np.asarray(sps.ssp.libraries[:2], "S")).tolist())
    assert libraries == ("mist", "c3k_er"), libraries
    if kind == "ubersed":
        params = ubersed_params(z, library_sigma_floor(sps, *seds.REST_WINDOW))
        params = adjust_stochastic_params(params)
    else:
        params = build_continuum_model(z)[1]
        params["add_neb_emission"] = dict(N=1, isfree=False, init=False)
        params["afe"] = dict(N=1, isfree=True, init=0.0, prior=TopHat(mini=-0.2, maxi=0.6))
    for k, v in HYPERS[hypers].items():
        params[k] = {**params[k], "isfree": False, "init": v}
    rest = DESI_WAV / (1 + z)
    good = (np.isfinite(unc) & (rest >= seds.REST_WINDOW[0]) & (rest < seds.REST_WINDOW[1])
            & (banded_to_csr(res).sum(axis=1).A1 >= 0.5))  # fmt: skip
    line_pix = np.zeros(good.size, bool)
    if kind == "ubersed":
        info = HyperSpecModel(params).emline_info
        names = np.char.strip(info["name"].astype(str))
        model = HyperSpecModel(params, line_columns=build_columns(info["name"]))
        good &= ~line_mask(DESI_WAV, z, info["wave"][np.isin(names, MASK_LINES)])
        # within 1500 km/s of the strong lines, each the nearest Cue line
        strong = [info["wave"][np.argmin(np.abs(info["wave"] - w))] for w in AIR_LINES.values()]
        line_pix = good & line_mask(DESI_WAV, z, strong, kms=1500.0)
    else:
        model = HyperSpecModel(params)
    obs = ResolutionMatrixSpectrum(wavelength=DESI_WAV.astype(float), resolution_matrix=res,
                                   flux=np.where(good, flux, 0.0), uncertainty=np.where(good, unc, np.inf),
                                   mask=good)  # fmt: skip
    obs.rectify()
    return model, obs, sps, line_pix


def check_stars(name, i, tid):
    """Check that the pocoMC best fit of ``tid`` has the same ln likelihood and pixels here."""
    model, obs, sps, _ = setup(name, i, "quiescent")
    with np.load(POCO / str(tid) / f"{tid}_poco_maxl.npz") as a:
        best = dict(zip(a["labels"].tolist(), a["best"], strict=True))
        best["logmass"] += planck18_mass_shift(float(a["z"]))  # that fit used the WMAP9 distance
        stored, same = float(a["lnlike"]), np.array_equal(a["good"], obs.mask)
    theta = np.array([best[k] for k in model.theta_labels()])
    lnl = float(lnprobfn(theta, model=model, observations=[obs], sps=sps, nested=True))
    assert same and abs(lnl - stored) < 0.5, (lnl, stored, int(obs.mask.sum()))
    return f"{tid}: pocoMC best fit ln L {stored:.2f}, here {lnl:.2f}, {obs.mask.sum()} pixels"


def fit_start(name, i, tid, hypers, k):
    """Fit target ``i`` from start ``k``, restart from the best point and write both results."""
    t0 = time.time()
    model, obs, sps, line_pix = setup(name, i, hypers)
    # Start k: the prior median moved by JITTER in each prior quantile, so log priors stay inside.
    q = 0.5 + (k > 0) * np.random.default_rng([tid, k]).normal(0.0, JITTER, model.theta.size)
    start = model.prior_transform(np.clip(q, 1e-3, 1 - 1e-3))
    tag = f"{tid} {hypers} {k}"
    saved = OUT / name / f"first_{tid}_{hypers}_{k}.npz"  # a killed job resumes from here
    if not saved.exists():
        res, _ = map_fit(model, [obs], sps, n_seeds=0, maxfev=MAXFEV, theta0=start, tag=tag)
        np.savez(saved, **{key: res[key] for key in ("x", "fun", "nfev", "success")})
    with np.load(saved) as d:
        first = {key: d[key] for key in d.files}
    best, _ = map_fit(model, [obs], sps, n_seeds=0, maxfev=MAXFEV, theta0=first["x"], tag=tag)
    pred = model.predict(best.x, [obs], sps=sps)[0][0]
    np.savez(OUT / name / f"fit_{tid}_{hypers}_{k}.npz", theta=best.x, labels=model.theta_labels(), start=start,
             fun=[first["fun"], best.fun], nfev=[first["nfev"], best.nfev], success=[first["success"], best.success],
             z=model.params["zred"], wave=DESI_WAV, flux=obs.flux, unc=obs.uncertainty, mask=obs.mask,
             line_pix=line_pix, pred=pred)  # fmt: skip
    return (f"{tag}: -ln p {first['fun']:.1f} then {best.fun:.1f}, nfev {first['nfev']} + {best.nfev}, "
            f"success {first['success']} {best.success}, {time.time() - t0:.0f} s")  # fmt: skip


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("prep", "run"))
    p.add_argument("name", help="fits the targets of targets_<NAME>.tsv")
    p.add_argument("--coadds", type=Path, help="folder of <hpx>/coadd-sv3-bright-<hpx>.fits (prep)")
    p.add_argument("--cache", help="SSP cache npz for this FSPS build (run)")
    p.add_argument("--workers", type=int, default=124)
    args = p.parse_args()
    if args.step == "prep":
        prep(args.name, args.coadds)
        raise SystemExit
    with np.load(OUT / args.name / "inputs.npz") as d:
        targets = list(enumerate(zip(d["target_id"].tolist(), d["model"].tolist(), strict=True)))
    seds._setup_process()
    sp = seds._ssp_population()  # kept for the life of the pool, as write_mock_seds does
    load_ssp_cache(sp, args.cache, free_speclib=True)
    assert not backends_are_initialized(), "a JAX backend started before the workers were forked"
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(
        args.workers, ctx, seds._init_worker, (0, None, ctx.Value("i", 0))
    ) as ex:
        for f in [ex.submit(check_stars, args.name, i, t) for i, (t, m) in targets if m == "stars"]:
            print(f.result(), flush=True)
        jobs = [(args.name, i, t, h, k) for k in range(N_STARTS) for i, (t, m) in targets for h in HYPERS
                if not (m == "stars" and h == "emission")
                and not (OUT / args.name / f"fit_{t}_{h}_{k}.npz").exists()]  # fmt: skip
        for f in as_completed([ex.submit(fit_start, *j) for j in jobs]):
            print(f.result(), flush=True)
