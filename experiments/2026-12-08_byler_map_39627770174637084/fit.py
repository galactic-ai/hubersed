"""MILES + Byler MAP of 39627770174637084 with fixed SFH hyperparameters.

Against 2026-09-24_nautilus_tauin, FSPS nebular emission (Byler+17 grids) replaces Cue, sigma_reg,
tau_eq, sigma_dyn and tau_dyn are fixed at the MILES + Cue max likelihood, and a one-start Powell
MAP replaces nautilus. Shared parameters start at that max likelihood.
FSPS must be the MILES build first on PYTHONPATH, with SPS_HOME holding the MILES spectra.

COMMAND: from the repository root,
``PYTHONPATH=<MILES fsps site> OMP_NUM_THREADS=1 uv run --no-sync python
experiments/2026-12-08_byler_map_39627770174637084/fit.py check``.
``check-cue`` checks the MILES + Cue max likelihood, and ``run`` fits and exports.

OUTPUT: results/2026-12-08_byler_map_39627770174637084/ (best_theta.json and
export/emission_line_39627770174637084_miles_byler.{npz,txt}).
"""

import argparse
import importlib.util
import json
import time
import warnings
from pathlib import Path

import numpy as np
from prospect.fitting import lnprobfn
from prospect.models.sedmodel import HyperSpecModel

from hubersed.fitting.chi2 import WAVE_OBS
from hubersed.fitting.map_fits import chi2_parts, get_sps, jitter_scale, lnp_split, map_fit
from hubersed.paths import PATHS
from hubersed.sps.config import build_continuum_model, build_full_model
from hubersed.sps.parameter_file import build_sps, mask_spectral_lines
from hubersed.sps.utils import planck18_mass_shift, universe_age_gyr

TID = 39627770174637084
HERE = Path(__file__).resolve().parent
OUT = PATHS["RESULTS"] / HERE.name
CUE_RUN = PATHS["RESULTS"] / "2026-09-24_nautilus_tauin" / "fit_export.npz"
CUE_TXT = PATHS["RESULTS"] / "2026-10-18_issue14_figures" / "export"
CUE_CHI2, CUE_NDOF = 11130.520, 4423  # header of the miles_cue export
HYPERS = ("sigma_reg", "tau_eq", "sigma_dyn", "tau_dyn")
HA_REST = (6553.0, 6573.0)
SIDE_REST = ((6490.0, 6530.0), (6600.0, 6640.0))  # H-alpha continuum bands, clear of [NII]
MAXFEV = 120_000


def load(name, path):
    """Load the file at ``path`` as module ``name``."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


F24 = load("fit_0924", HERE.parent / "2026-09-24_nautilus_tauin" / "fit.py")
EXPORT = load("export_1018", HERE.parent / "2026-10-18_issue14_figures" / "export.py")


def load_obs():
    """Return z, flux, unc, the good & in_miles mask and the observation, checked against 09-24."""
    z, flux, unc, good, in_miles = F24.load_data(TID)
    mask = good & in_miles
    d = np.load(CUE_RUN)
    assert z == float(d["zred"]) and np.array_equal(mask, d["mask"]), "data differ from 09-24"
    assert np.array_equal(flux[mask], d["flux"][mask]), "flux differs from 09-24"
    assert np.array_equal(unc[mask], d["uncertainty"][mask]), "uncertainty differs from 09-24"
    return z, flux, unc, mask, F24.make_obs(flux, unc, mask)


def cue_best(z):
    """Return the 09-24 MILES + Cue model and its max likelihood theta, split by name."""
    d = np.load(CUE_RUN)
    i = int(np.argmax(d["log_like"]))
    assert i == int(d["best_index"])
    model = F24.make_model(z)
    assert list(model.theta_labels()) == [str(x) for x in d["theta_labels"]]
    theta = d["points"][i].astype(float)
    return model, theta, {k: theta[v].copy() for k, v in model.theta_index.items()}


def pix(z, lo, hi):
    """Return the pixels with rest wavelength in [lo, hi]."""
    rest = np.asarray(WAVE_OBS, float) / (1 + z)
    return (rest >= lo) & (rest <= hi)


def make_model(z):
    """Return the MILES + Byler model and its start theta, with notes on the start values.

    tau_in is fixed at the age at z and the four SFH hyperparameters at the Cue max likelihood.
    """
    _, _, cue = cue_best(z)
    cont_model, cont_tmpl = build_continuum_model(z)
    _, tmpl = build_full_model(cont_tmpl, cont_model.theta, cont_model)
    tmpl["tau_in"]["isfree"] = False
    tmpl["tau_in"]["init"] = universe_age_gyr(z)
    for k in HYPERS:
        tmpl[k]["isfree"] = False
        tmpl[k]["init"] = float(cue[k][0])
    model = HyperSpecModel(tmpl)

    start = cue
    theta = model.theta.copy()
    notes = []
    for k, inds in model.theta_index.items():
        if k not in start:
            notes.append(f"{k} has no Cue counterpart, start {theta[inds]}")
            continue
        v = np.array(start[k], float)
        rng = getattr(model.config_dict[k]["prior"], "range", None)
        if k != "logsfr_ratios" and rng is not None:
            lo, hi = float(np.atleast_1d(rng[0])[0]), float(np.atleast_1d(rng[1])[0])
            eps = 1e-6 * (hi - lo)
            w = np.clip(v, lo + eps, hi - eps)
            if not np.array_equal(w, v):
                notes.append(f"{k} start {v} outside [{lo:g}, {hi:g}], moved to {w}")
            v = w
        theta[inds] = v
    dropped = sorted(set(cue) - set(model.theta_index) - set(HYPERS))
    notes.append(f"Cue-only parameters dropped: {dropped}")
    return model, theta, notes


def lnp(model, theta, obs, sps):
    """Return the log posterior, with prospect warnings hidden."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(lnprobfn(theta, model=model, observations=obs, sps=sps, nested=False))


def halpha(z, flux, mask, sp):
    """Return the model and data H-alpha excess over a side band continuum, and model peak/cont."""
    win = pix(z, *HA_REST)
    side = pix(z, *SIDE_REST[0]) | pix(z, *SIDE_REST[1])
    wave = np.asarray(WAVE_OBS, float)
    cm = np.median(sp[side & mask])
    cd = np.median(flux[side & mask])
    sel = win & mask
    return (
        float(np.trapezoid(sp[sel] - cm, wave[sel])),
        float(np.trapezoid(flux[sel] - cd, wave[sel])),
        float(sp[win].max() / cm),
    )


def check_cue():
    """Evaluate the 09-24 MILES + Cue model at its max likelihood and compare with the export."""
    z, flux, unc, mask, obs = load_obs()
    model, theta, _ = cue_best(z)
    s = get_sps()
    cue = s["cue"]
    print(f"libraries {cue.ssp.libraries}, saved chi2 {CUE_CHI2} over {CUE_NDOF} dof")
    d = np.load(CUE_RUN)
    old = d["spec_best"]
    line = mask & ~mask_spectral_lines(WAVE_OBS, mask, z, s["line_waves"], halfwidth_kms=1500.0)
    rest = np.asarray(WAVE_OBS, float) / (1 + z)
    r2 = np.zeros_like(flux)
    r2[mask] = ((flux[mask] - old[mask]) / unc[mask]) ** 2
    print(
        f"saved 09-24 model: chi2 {r2[mask].sum():.3f}, of which line pixels {r2[line].sum():.1f} "
        f"({line.sum()} px)"
    )
    shift = planck18_mass_shift(z)
    th_p18 = theta.copy()
    th_p18[model.theta_index["logmass"]] += shift
    for tag, th in (("as saved", theta), (f"logmass + {shift:.5f} (Planck18)", th_p18)):
        sp, st = chi2_parts(model, th, obs, cue, line)
        r = sp / old
        c = mask & ~line
        q16, q50, q84 = np.percentile(r[c], [16, 50, 84])
        print(
            f"{tag}: chi2 {st['chi2']:.3f} over {st['npix']} px, ndof {st['npix'] - len(th)}, "
            f"chi2_red {st['chi2_red']:.4f}, line pixels {st['chi2'] * st['chi2_line_frac']:.1f}. "
            f"Model / saved model on continuum {q50:.4f} ({q16:.4f} to {q84:.4f}), "
            f"rest < 4500 A {np.median(r[c & (rest < 4500)]):.4f}, "
            f"rest > 6000 A {np.median(r[c & (rest > 6000)]):.4f}, "
            f"line pixels {np.median(r[line]):.4f}"
        )


def check():
    """Print the start values, the H-alpha check at the start and the likelihood call time."""
    z, flux, unc, mask, obs = load_obs()
    sps = build_sps(zcontinuous=1, zero_library_resolution=True)
    print(f"libraries {sps.ssp.libraries}")
    model, th0, notes = make_model(z)
    print("\n".join(notes))
    print("fixed", {k: float(np.atleast_1d(model.params[k])[0]) for k in (*HYPERS, "tau_in")})
    for k, v in zip(model.theta_labels(), th0, strict=True):
        print(f"  start {k} {v:.6g}")

    t0 = time.time()
    lp0 = lnp(model, th0, obs, sps)
    first = time.time() - t0
    sp, st = chi2_parts(model, th0, obs, sps, pix(z, *HA_REST))
    ew = np.asarray(sps.ssp.emline_wavelengths)
    iha = int(np.argmin(np.abs(ew - 6564.6)))
    em, ed, peak = halpha(z, flux, mask, sp)
    print(f"start lnpost {lp0:.3f}, chi2 {st['chi2']:.3f} over {st['npix']} px")
    print(
        f"H-alpha at start: FSPS line {ew[iha]:.2f} A, luminosity {model._eline_lum[iha]:.4g} "
        f"(prospect units), model / data excess over continuum {em / ed:.4f}, "
        f"model peak / continuum {peak:.3f}"
    )

    rng = np.random.default_rng(0)
    scale = jitter_scale(model, th0, 0.05)
    labels = list(model.theta_labels())
    times, slow = [], []
    for _ in range(30):
        th = th0.copy()
        j = rng.integers(th.size)
        th[j] += rng.normal(0, scale[j])
        t0 = time.time()
        lnp(model, th, obs, sps)
        times.append(time.time() - t0)
        if times[-1] > 1.0:
            slow.append(f"{labels[j]} to {th[j]:.4g} took {times[-1]:.1f} s")
    t = float(np.median(times))
    print(
        f"likelihood call: first {first:.2f} s, then median {t:.3f} s (max {max(times):.3f} s) "
        f"over 30 one-parameter moves. {MAXFEV} calls take at most {MAXFEV * t / 3600:.1f} h"
    )
    print(f"slow calls: {slow or 'none'}")


def run():
    """Run the one-start Powell MAP, save the best theta and export the best fit."""
    OUT.mkdir(parents=True, exist_ok=True)
    z, flux, unc, mask, obs = load_obs()
    sps = build_sps(zcontinuous=1, zero_library_resolution=True)
    assert b"miles" in sps.ssp.libraries, f"not the MILES build: {sps.ssp.libraries}"
    model, th0, notes = make_model(z)
    print("\n".join(notes), flush=True)
    s0 = lnp_split(model, th0, obs, sps)
    t0 = time.time()
    best, info = map_fit(model, obs, sps, n_seeds=0, maxfev=MAXFEV, theta0=th0, tag=str(TID))
    sec = time.time() - t0
    s1 = lnp_split(model, best.x, obs, sps)
    ha = pix(z, *HA_REST)
    sp, st = chi2_parts(model, best.x, obs, sps, ha)
    r2 = np.where(mask, ((flux - sp) / unc) ** 2, 0.0)

    labels = list(model.theta_labels())
    edges = []
    for k, inds in model.theta_index.items():
        rng = getattr(model.config_dict[k]["prior"], "range", None)
        if k == "logsfr_ratios" or rng is None:
            continue
        lo, hi = float(np.atleast_1d(rng[0])[0]), float(np.atleast_1d(rng[1])[0])
        v = float(best.x[inds][0])
        if min(v - lo, hi - v) < 1e-3 * (hi - lo):
            edges.append(f"{k} {v:.6g} in [{lo:g}, {hi:g}]")
    rec = {
        "targetid": TID,
        "z": z,
        "labels": labels,
        "theta_start": th0.tolist(),
        "theta_best": best.x.tolist(),
        "best": {k: best.x[v].tolist() for k, v in model.theta_index.items()},
        "fixed": {k: float(np.atleast_1d(model.params[k])[0]) for k in (*HYPERS, "tau_in")},
        "start_notes": notes,
        "lnp_start": s0,
        "lnp_best": s1,
        "nfev": int(best.nfev),
        "maxfev": MAXFEV,
        "message": str(best.message),
        "success": bool(best.success),
        "seconds": sec,
        "chi2": st["chi2"],
        "npix": st["npix"],
        "chi2_halpha": float(r2[ha & mask].sum()),
        "npix_halpha": int((ha & mask).sum()),
        "prior_edges": edges,
        "optim": info,
    }
    (OUT / "best_theta.json").write_text(json.dumps(rec, indent=1))

    EXPORT.OUT = OUT
    fit_line = (
        f"MILES + Byler MAP, {HERE.name}, one-start Powell (DR1 coadd, MILES window); "
        + ", ".join(f"{k}={rec['fixed'][k]:.5g}" for k in (*HYPERS, "tau_in"))
        + " fixed"
    )
    EXPORT.write("miles_byler", fit_line, np.asarray(WAVE_OBS, float), z, flux, unc, mask, sp,
                 model.ndim, EXPORT.theta_dict(labels, best.x))  # fmt: skip
    new = np.loadtxt(OUT / "export" / f"emission_line_{TID}_miles_byler.txt")
    old = np.loadtxt(CUE_TXT / f"emission_line_{TID}_miles_cue.txt")
    assert np.array_equal(new[:, :5], old[:, :5], equal_nan=True), "grid or data columns differ"

    print(
        f"lnpost start {s0['lnpost']:.3f} best {s1['lnpost']:.3f}, nfev {best.nfev} of {MAXFEV}, "
        f"{best.message}, {sec / 3600:.2f} h"
    )
    print(
        f"chi2 {st['chi2']:.3f} over {st['npix']} px, chi2/N {st['chi2'] / st['npix']:.4f}, "
        f"chi2_red {st['chi2_red']:.4f}; H-alpha chi2/N "
        f"{rec['chi2_halpha'] / rec['npix_halpha']:.3f} over {rec['npix_halpha']} px"
    )
    print(f"on a prior edge: {edges or 'none'}")
    print(f"gas_logz {rec['best']['gas_logz'][0]:.4f}, gas_logu {rec['best']['gas_logu'][0]:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["check-cue", "check", "run"])
    args = parser.parse_args()
    {"check-cue": check_cue, "check": check, "run": run}[args.step]()
