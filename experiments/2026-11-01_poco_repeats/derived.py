"""Literature quantities of one target for the five ladder runs, from posterior and prior draws.

Mass, t_age, t50, t95, light-weighted age, sSFR, D, metallicity and sigma_smooth after
Tacchella+2022, Suess+2022 and Slob+2024, from 1000 posterior and 1000 prior draws (seeds 0 and 1).
The table moves masses and SFRs from the fits' WMAP9 distance to Planck18 (planck18_mass_shift).
COMMAND: ``uv run --no-sync python experiments/2026-11-01_poco_repeats/derived.py draws --tid <TID>``.
Then derived.slurm runs ``derived.py fsps --tid <TID> --run <RUN>`` once per run with that run's
build. Then ``derived.py table --tid <TID>``.
OUTPUT: results/2026-11-01_poco_repeats/<TID>/derived/ draws_<RUN>.npz, fsps_<RUN>.npz, derived.txt.
"""

# %%
import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np

from hubersed.io import desi
from hubersed.paths import PATHS
from hubersed.sps.utils import planck18_mass_shift

if os.environ.get("SPEC_DATA"):  # staged Parquet dataset; data/ is not mounted on compute nodes
    desi.load_spectrum.__defaults__ = (
        Path(os.environ["SPEC_DATA"]) / "datasets" / "desi_sv3_bright_v1",
    )

HERE = Path(__file__).resolve().parent
RES = PATHS["RESULTS"] / HERE.name
NDRAW = 1000
RUNS = {
    "miles": "MILES",
    "c3k_hr": "C3K HR (degraded)",
    "c3k_hr_afe": "C3K HR + afe (degraded)",
    "afe0": "C3K ER + R matrix, afe 0, DR1 coadd",
    "dr1": "C3K ER + afe + R matrix, DR1 coadd",
    "recoadd": "C3K ER + afe + R matrix, recoadd",
}
LW_WINDOW = (5580.0, 6820.0)


def load(name, path):
    """Load the file at ``path`` as module ``name``."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def out_dir(tid):
    """Return the output folder of ``tid``, created if needed."""
    d = RES / str(tid) / "derived"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cosmic_to_z():
    """Return a function from cosmic time in Gyr to redshift, Planck18 as the age bins."""
    from hubersed.sps.utils import universe_age_gyr

    zz = np.concatenate([np.linspace(0, 1, 2001), np.geomspace(1.0005, 30, 4000)])
    tt = np.asarray(universe_age_gyr(zz), float)
    order = np.argsort(tt)
    return lambda t: np.interp(t, tt[order], zz[order], left=np.nan, right=np.nan)


def sfh_quantities(model, theta, t_obs, t_to_z):
    """Return the SFH-only quantities of one parameter vector, in Gyr, Msun and Msun/yr."""
    model.set_parameters(np.asarray(theta, float))
    ab = 10 ** np.asarray(model.params["agebins"], float)  # lookback edges, yr
    m = np.asarray(model.params["mass"], float)  # formed per bin, Msun
    t0, t1 = ab[:, 0], ab[:, 1]
    sfr = m / (t1 - t0)
    mtot = m.sum()
    q = {"logmass_formed": np.log10(mtot)}
    q["t_age"] = float(np.sum(m * (t0 + t1) / 2) / mtot / 1e9)
    # fraction of the mass formed at lookback >= t, linear inside each bin
    edges = np.append(t0, t1[-1])
    frac_older = np.append(np.cumsum(m[::-1])[::-1], 0.0) / mtot
    for p in (50, 95):
        t = np.interp(p / 100, frac_older[::-1], edges[::-1]) / 1e9
        q[f"t{p}"] = float(t)
        q[f"z{p}"] = float(t_to_z(t_obs - t))
    for name, span in (("sfr100", 1e8), ("sfr10", 1e7)):
        overlap = np.clip(np.minimum(t1, span) - t0, 0, None)
        q[name] = float(np.sum(sfr * overlap) / span)
    q["D"] = q["sfr100"] * t_obs * 1e9 / mtot
    return q


def draws(tid):
    """Write posterior and prior draws and their SFH-only quantities for every run."""
    lc = load("ladder_corner", HERE / "ladder_corner.py")
    lh = load("ladder_hist", HERE / "ladder_hist.py")
    ana, rr = lc.runs(tid)
    assert [r[0] for r in rr] == list(RUNS.values()), [r[0] for r in rr]
    logz, _ = lh.mist2_logz(RES / "mist2_zh.txt")
    t_to_z = cosmic_to_z()
    from hubersed.sps.utils import universe_age_gyr

    for key, (label, _, model, _, w, theta) in zip(RUNS, rr, strict=True):
        z = float(np.atleast_1d(model.params["zred"])[0])
        t_obs = float(universe_age_gyr(z))
        post = theta[np.random.default_rng(0).choice(len(w), size=NDRAW, p=w)]
        u = np.random.default_rng(1).uniform(size=(NDRAW, model.ndim))
        prior = np.array([model.prior_transform(x) for x in u])
        labels = list(model.theta_labels())
        out = {"labels": np.array(labels), "z": z, "t_obs": t_obs}
        for kind, th in (("post", post), ("prior", prior)):
            qs = [sfh_quantities(model, t, t_obs, t_to_z) for t in th]
            out[f"theta_{kind}"] = th
            for k in qs[0]:
                out[f"{kind}_{k}"] = np.array([q[k] for q in qs])
            col = {p: th[:, i] for i, p in enumerate(labels)}
            afe = col.get("afe", np.zeros(len(th)))
            out[f"{kind}_logzsol"] = col["logzsol"]
            out[f"{kind}_afe"] = afe
            out[f"{kind}_logz_zsun"] = logz(col["logzsol"], afe)
            out[f"{kind}_sigma_smooth"] = col["sigma_smooth"]
        path = out_dir(tid) / f"draws_{key}.npz"
        np.savez(path, **out)
        print(f"{label}: wrote {path}", flush=True)


def commit_room_gib():
    """Return CommitLimit minus Committed_AS of this node in GiB (strict overcommit)."""
    with open("/proc/meminfo") as f:
        kb = {line.split(":")[0]: int(line.split()[1]) for line in f}
    return (kb["CommitLimit"] - kb["Committed_AS"]) / 2**20


def fsps(tid, key, n=None, build=0):
    """Write the FSPS surviving fraction and light-weighted ages of the draws of run ``key``.

    Parameters
    ----------
    n : int, optional
        Run only the first n draws of each kind, written to a probe file, for timing.
    build : int
        If nonzero, build every C3K SSP slot first with at most this many helpers.
    """
    if key == "dr1":
        poco = load("quiescent_fit", HERE / "fit.py").load_poco(tid)
    else:
        poco = load("fit_ladder", HERE / "fit_ladder.py").load_ladder(tid, key)
    model, _, sps = poco.state()
    if build and getattr(sps.ssp, "build_ssps", None) is not None and key != "miles":
        k = max(1, min(build, int((commit_room_gib() - 10) // 15)))
        t0 = time.time()
        sps.ssp.build_ssps(processes=k)
        print(f"{key}: built SSP slots with {k} helpers in {time.time() - t0:.0f} s", flush=True)
    d = np.load(out_dir(tid) / f"draws_{key}.npz")
    assert list(d["labels"]) == list(model.theta_labels()), "draws were made with another model"
    out = {}
    for kind in ("post", "prior"):
        mfrac, lw, mw, t0 = [], [], [], time.time()
        for i, theta in enumerate(d[f"theta_{kind}"][:n]):
            model.set_parameters(theta)
            _, _, mf = sps.get_galaxy_spectrum(**model.params)
            tmax = 10 ** np.max(model.params["agebins"]) / 1e9
            sps.ssp.params["compute_light_ages"] = True
            wave, ages = sps.ssp.get_spectrum(tage=tmax, peraa=False)
            mw.append(float(sps.ssp.stellar_mass))
            sps.ssp.params["compute_light_ages"] = False
            band = (wave >= LW_WINDOW[0]) & (wave <= LW_WINDOW[1])
            lw.append(float(np.trapezoid(ages[band], wave[band]) / np.ptp(wave[band])))
            mfrac.append(float(mf))
            if i in (0, 9, 99) or (i + 1) % 250 == 0:
                print(
                    f"{key} {kind} {i + 1} draws, {(time.time() - t0) / (i + 1):.2f} s each",
                    flush=True,
                )
        out[f"{kind}_mfrac"] = np.array(mfrac)
        out[f"{kind}_lw_age"] = np.array(lw)
        out[f"{kind}_mw_age_fsps"] = np.array(mw)
    path = out_dir(tid) / (f"fsps_{key}.npz" if n is None else f"fsps_{key}_probe{n}.npz")
    np.savez(path, **out)
    print(f"wrote {path}", flush=True)
    with open("/proc/self/status") as f:
        print("".join(line for line in f if line.split(":")[0] in ("VmData", "VmHWM")), flush=True)


ROWS = (
    ("logmass_formed", "log M formed [Msun]", 1),
    ("logmass_surv", "log M surviving [Msun]", 1),
    ("t_age", "t_age, mass-weighted [Gyr]", 1),
    ("lw_age", "light-weighted age 5580-6820 A [Gyr]", 1),
    ("t50", "t50 lookback [Gyr]", 1),
    ("z50", "z at t50", 1),
    ("t95", "t95 lookback [Gyr]", 1),
    ("z95", "z at t95", 1),
    ("log_ssfr100", "log sSFR 100 Myr [1/yr]", 1),
    ("log_sfr10", "log SFR 10 Myr [Msun/yr]", 1),
    ("D", "D = sSFR100 t_H (M formed)", 1),
    ("f_quiescent", "share with D < 1/20", 1),
    ("f_below_third", "share with D < 1/3", 1),
    ("logz_zsun", "log Z/Zsun (MIST2)", 1),
    ("logzsol", "logzsol ([Fe/H] if afe free)", 1),
    ("afe", "[alpha/Fe]", 1),
    ("sigma_smooth", "sigma [km/s]", 1),
)


def table(tid):
    """Write 16, 50 and 84 per cent quantiles of every quantity, posterior and prior, per run."""
    d_out = out_dir(tid)
    cols = {}
    for key in RUNS:
        d = dict(np.load(d_out / f"draws_{key}.npz"))
        f = dict(np.load(d_out / f"fsps_{key}.npz"))
        for kind in ("post", "prior"):
            c = {k[len(kind) + 1 :]: v for k, v in d.items() if k.startswith(kind + "_")}
            # the fits used Prospector's WMAP9 distance; masses and SFRs move to Planck18
            shift = planck18_mass_shift(float(d["z"]))
            c["logmass_formed"] = c["logmass_formed"] + shift
            c["sfr100"], c["sfr10"] = c["sfr100"] * 10**shift, c["sfr10"] * 10**shift
            c["logmass_surv"] = c["logmass_formed"] + np.log10(f[f"{kind}_mfrac"])
            c["lw_age"] = f[f"{kind}_lw_age"]
            with np.errstate(divide="ignore"):
                c["log_ssfr100"] = np.log10(c["sfr100"]) - c["logmass_surv"]
                c["log_sfr10"] = np.log10(c["sfr10"])
            c["f_quiescent"] = np.full(1, np.mean(c["D"] < 1 / 20))
            c["f_below_third"] = np.full(1, np.mean(c["D"] < 1 / 3))
            if key in ("miles", "c3k_hr"):
                c["afe"] = np.full_like(c["afe"], np.nan)
            cols[(key, kind)] = c
    lines = [f"{'quantity':38s} " + " ".join(f"{k:>26s}" for k in RUNS)]
    for name, desc, _ in ROWS:
        for kind in ("post", "prior"):
            cells = []
            for key in RUNS:
                v = cols[(key, kind)][name]
                ok = np.isfinite(v)
                if ok.mean() < 0.5:
                    cells.append(
                        f"{'-' if not ok.any() else f'{100 * ok.mean():.0f}% defined':>26s}"
                    )
                    continue
                if v.size == 1:
                    cells.append(f"{v[0]:9.3f}".rjust(26))
                    continue
                a, m, b = np.percentile(v[ok], [16, 50, 84])
                tag = "" if ok.all() else f" {100 * ok.mean():.0f}%"
                cells.append(f"{m:+9.3f} -{m - a:.3f} +{b - m:.3f}{tag}".rjust(26))
            lines.append(f"{(desc if kind == 'post' else '  prior'):38s} " + " ".join(cells))
    lines += [
        "",
        "median -(median - q16) +(q84 - median) over 1000 draws; 'prior' rows use 1000 prior draws.",
        "A percentage marks the share of draws where the quantity is finite. Share rows are single",
        "numbers. afe is fixed or absent for miles and c3k_hr. See the docstring for definitions.",
    ]
    path = d_out / "derived.txt"
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=("draws", "fsps", "table"))
    ap.add_argument("--tid", type=int, required=True)
    ap.add_argument("--run", choices=list(RUNS))
    ap.add_argument("--n", type=int, default=None, help="fsps only: first n draws, for a probe")
    ap.add_argument("--build", type=int, default=0, help="fsps only: SSP build helpers, 0 for lazy")
    a = ap.parse_args()
    if a.action == "draws":
        draws(a.tid)
    elif a.action == "fsps":
        fsps(a.tid, a.run, a.n, a.build)
    else:
        table(a.tid)
