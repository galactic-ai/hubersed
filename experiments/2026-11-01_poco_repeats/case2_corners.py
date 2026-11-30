"""Corner of the continuum case 39633332836764152, in the design of the 11-07 case-1 corners.

One corner of the stellar and dust parameters with paper steps 1 (MILES), 2 (C3K ER + R matrix,
afe 0, DR1), 3 (as 2 with free afe) and 4 (recoadd) overlaid. Each run uses the 1000 posterior draws
of derived.py.
log Z*/Zsun is derived.py's MIST2 log10(Z/Zsun) at [Fe/H] = logzsol and the run's [alpha/Fe]
(0 for MILES). FSPS sets the MIST Z grid to 10^[Fe/H] zsol (sps_setup.f90), so logzsol is [Fe/H].
The inset in the empty upper triangle shows the sSFR of each age bin, the bin's SFR over the surviving
mass of each draw, as the median and 16-84% of the same draws; each run's model is built as in
ladder_corner.py to turn the draws into bin masses. Masses move from the fits' WMAP9 distance to
Planck18 (planck18_mass_shift); the sSFR inset is a ratio and does not move.
INPUTS: results/2026-11-01_poco_repeats/<TID>/derived/ draws_<RUN>.npz and fsps_<RUN>.npz;
FastSpecFit v4.0 and Li+26 in data/.
COMMAND: ``uv run --no-sync python experiments/2026-11-01_poco_repeats/case2_corners.py``.
OUTPUT: results/2026-11-01_poco_repeats/39633332836764152/corners_case2.pdf and .png.
"""

# %%
import importlib.util
import sys
from pathlib import Path

import corner
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import norm

from hubersed.paths import PATHS
from hubersed.plotting.sfh import LOOKBACK_LABEL, plot_ssfr
from hubersed.plotting.style import use_apj_style
from hubersed.sps.utils import planck18_mass_shift

TID = 39633332836764152
HERE = Path(__file__).resolve().parent
RES = PATHS["RESULTS"] / HERE.name
OUT = RES / str(TID)
RUNS = {  # derived.py run: label, colour of ladder_plot.py; drawn in this order
    "miles": ("1 MILES", "#D55E00"),
    "afe0": ("2 C3K ER + R matrix", "#CC79A7"),
    "dr1": ("3 C3K ER + R matrix + afe", "#009E73"),
    "recoadd": ("4 as 3, recoadd", "#0072B2"),
}
NAMES = {
    "logmass_surv": r"$\log M_\star/M_\odot$",
    "logz_zsun": r"$\log Z_\star/Z_\odot$",
    "sigma_smooth": r"$\sigma_\star$ [km s$^{-1}$]",
    "t50": r"$t_{50}$ [Gyr]",
    "dust2": r"$\tau_2$",
    "dust_index": r"$n$",
}
N_BINS = 30
HIST2D = dict(bins=N_BINS, smooth=1.0, levels=(0.68, 0.95), fill_contours=True,
              plot_datapoints=False, plot_density=False)  # fmt: skip


def samples(run):
    """Return the posterior draws of ``run`` by quantity name."""
    d = np.load(OUT / "derived" / f"draws_{run}.npz")
    f = np.load(OUT / "derived" / f"fsps_{run}.npz")
    labels = list(d["labels"])
    th = d["theta_post"]
    return {
        "logmass_surv": d["post_logmass_formed"]
        + np.log10(f["post_mfrac"])
        + planck18_mass_shift(float(d["z"])),  # the fits used WMAP9 distances
        "logz_zsun": d["post_logz_zsun"],
        "sigma_smooth": d["post_sigma_smooth"],
        "t50": d["post_t50"],
        "dust2": th[:, labels.index("dust2")],
        "dust_index": th[:, labels.index("dust_index")],
    }


def load(name, path):
    """Load the file at ``path`` as module ``name``."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def models():
    """Return the model of each run, built as in ladder_corner.py."""
    f08 = load("fit_1008", HERE.parent / "2026-10-08_continuum_outlier" / "fit.py")
    poco = load("quiescent_fit", HERE / "fit.py").load_poco(TID)
    ladder = load("fit_ladder", HERE / "fit_ladder.py")
    z = float(np.load(OUT / f"{TID}_poco_maxl.npz")["z"])
    return {
        "miles": f08.make_model(z, False, "none"),
        "afe0": ladder.afe_zero(poco.make_model)(z),
        "dr1": poco.make_model(z),
        "recoadd": poco.make_model(z),
    }


def bin_ssfr(model, run):
    """Return the lookback edges in Gyr and the sSFR of each age bin and draw of ``run``, in 1/yr.

    Each bin's SFR is divided by the surviving mass of its draw, as derived.py does for sSFR.
    """
    d = np.load(OUT / "derived" / f"draws_{run}.npz")
    f = np.load(OUT / "derived" / f"fsps_{run}.npz")
    assert list(model.theta_labels()) == list(d["labels"]), f"{run}: labels differ"
    rows = []
    for theta, logm in zip(d["theta_post"], d["post_logmass_formed"], strict=True):
        model.set_parameters(theta)
        m = np.asarray(model.params["mass"], float)
        assert np.isclose(np.log10(m.sum()), logm, rtol=0, atol=1e-6), f"{run}: mass differs"
        ab = 10 ** np.asarray(model.params["agebins"], float)  # lookback edges, yr
        rows.append(m / (ab[:, 1] - ab[:, 0]))
    edges = np.append(ab[:, 0], ab[-1, 1]) / 1e9
    m_surv = 10 ** d["post_logmass_formed"] * f["post_mfrac"]
    return edges, np.array(rows) / m_surv[:, None]


def draw_sfh(ax, ssfr, size):
    """Draw the median and 16-84% sSFR per age bin of every run into ``ax``."""
    for i, (run, (label, colour)) in enumerate(RUNS.items()):
        edges, s = ssfr[run]
        lo, med, hi = np.percentile(s, [16, 50, 84], axis=0)
        ax.stairs(hi, edges, baseline=lo, fill=True, color=colour, alpha=0.25, lw=0)
        guides = {} if i == 0 else {"guides": ()}  # the 10 and 100 Myr guides once
        kw = {"color": colour, "lw": 1.5, "baseline": None}  # no drop to zero at the ends
        plot_ssfr(ax, edges, med, label=label, ssfr_kw=kw, **guides)
    ax.get_legend().remove()
    ax.set_xlabel(LOOKBACK_LABEL, fontsize=size)
    ax.yaxis.label.set_size(size)
    print(f"sSFR inset: x {ax.get_xlim()}, y {ax.get_ylim()} (autoscaled)")


# %% catalog values, as experiments/2026-11-25_case2_caveats/catalogs.py
with fits.open(
    PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits", memmap=True
) as h:
    fs = h["SPECPHOT"].data
    i = int(np.flatnonzero(np.asarray(fs["TARGETID"], np.int64) == TID)[0])
    fsf_m, fsf_sig = float(fs["LOGMSTAR"][i]), float(fs["VDISP"][i])
    fsf_sig_err = float(fs["VDISP_IVAR"][i]) ** -0.5
with fits.open(PATHS["DATA"] / "LI26_VAC" / "BGS_catalog.fits", memmap=True) as h:
    zc, fr = h["ZCAT"].data, h["FIT_RES"].data
    (j,) = np.flatnonzero(zc["TARGETID"] == TID)
    li_m, li_sig = np.log10(float(np.ravel(fr["M"][j])[0])), float(np.ravel(fr["vd"][j])[0])
CATALOG = {"FastSpecFit": "--", "Li+26": "-."}  # catalog: line style
MARKS = {  # quantity: (value, catalog)
    "logmass_surv": ((li_m, "Li+26"),),  # FastSpecFit's mass h convention is unresolved
    "sigma_smooth": ((li_sig, "Li+26"),),  # FastSpecFit is drawn as its Gaussian instead
}
print(f"FastSpecFit log M {fsf_m:.3f}, sigma {fsf_sig:.1f}; Li+26 log M {li_m:.3f}, "
      f"sigma {li_sig:.1f}")  # fmt: skip

# %% posterior draws
SAMP = {run: samples(run) for run in RUNS}
for run, s in SAMP.items():
    q = {n: np.percentile(v, [16, 50, 84]) for n, v in s.items()}
    print(run, ", ".join(f"{n} {m:.3f} -{m - a:.3f} +{b - m:.3f}" for n, (a, m, b) in q.items()))
# axis ranges span these quantiles of the draws; t50 is cut to 5-95% (Nikhil, 2026-11-30)
TAIL = {"t50": 0.05}
T50_TICKS = (6.2, 6.6)  # Gyr
SSFR = {run: bin_ssfr(model, run) for run, model in models().items()}


def draw_corner(fig, names, runs, label_size=10, labelpad=0.0):
    """Draw the corner of ``names`` for every run in ``runs`` into ``fig``."""
    ranges = []
    for n in names:
        tail = TAIL.get(n, 0.001)
        lo = min(np.quantile(SAMP[r][n], tail) for r in runs)
        hi = max(np.quantile(SAMP[r][n], 1 - tail) for r in runs)
        extra = [v for v, _ in MARKS.get(n, ())]
        lo, hi = min([lo, *extra]), max([hi, *extra])
        ranges.append((lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo)))
        if n in TAIL:
            a, b = ranges[-1]
            out = {r: int(np.sum((SAMP[r][n] < a) | (SAMP[r][n] > b))) for r in runs}
            print(f"{n} axis {a:.2f}-{b:.2f}; draws outside it: {out}")
    for run in runs:
        s, colour = SAMP[run], RUNS[run][1]
        w = np.full(len(s["t50"]), 1 / len(s["t50"]))
        corner.corner(np.column_stack([s[n] for n in names]), weights=w, range=ranges,
                      labels=list(names.values()), color=colour, fig=fig, smooth1d=1.0,
                      max_n_ticks=2, labelpad=labelpad, label_kwargs={"fontsize": label_size},
                      **HIST2D)  # fmt: skip
    k = len(names)
    axes = np.array(fig.axes).reshape(k, k)
    if "sigma_smooth" in names:  # FastSpecFit sigma_* as a Gaussian, binned and scaled as the runs
        j = list(names).index("sigma_smooth")
        edges = np.linspace(*ranges[j], N_BINS + 1)
        prob = np.diff(norm.cdf(edges, loc=fsf_sig, scale=fsf_sig_err))
        axes[j, j].stairs(prob, edges, color="k", ls=CATALOG["FastSpecFit"], lw=0.8)
    for i in range(k):
        axes[i, i].relim()
        axes[i, i].autoscale(axis="y")
        axes[i, i].set_ylim(bottom=0)
    for j, n in enumerate(names):
        marks = [(v, "k", CATALOG[c]) for v, c in MARKS.get(n, ())]
        for v, colour, ls in marks:
            for i in range(j, k):
                axes[i, j].axvline(v, color=colour, ls=ls, lw=0.8)
            for c in range(j):
                axes[j, c].axhline(v, color=colour, ls=ls, lw=0.8)
    if "t50" in names:  # fixed ticks, so none sits on the axis edge next to a neighbour's label
        j = list(names).index("t50")
        for i in range(j, k):
            axes[i, j].set_xticks(T50_TICKS)
        for c in range(j):
            axes[j, c].set_yticks(T50_TICKS)
        for lab in [*axes[k - 1, j].get_xticklabels(), *axes[j, 0].get_yticklabels()]:
            lab.set_rotation(45)


# %% one full-width corner, the sSFR inset in its empty upper triangle and the legend above
FS = 12  # every label, tick label and legend entry (Nikhil, 2026-11-25)
W, LEFT, RIGHT, BOTTOM, TOP = 7.1, 0.95, 0.02, 1.0, 0.9  # inches; TOP holds the legend
k = len(NAMES)
box = W - LEFT - RIGHT
H = BOTTOM + box + TOP
use_apj_style()
with plt.rc_context({"xtick.labelsize": FS, "ytick.labelsize": FS}):
    fig = plt.figure(figsize=(W, H))
    draw_corner(fig, NAMES, list(RUNS), label_size=FS, labelpad=0.2)
    fig.subplots_adjust(left=LEFT / W, right=1 - RIGHT / W, bottom=BOTTOM / H, top=1 - TOP / H,
                        wspace=0.06, hspace=0.06)  # fmt: skip
    # the inset fills the empty 2 x 4 block of rows 0-1 and columns 2-5, its labels inside the block
    axes = np.array(fig.axes).reshape(k, k)
    tl, br = axes[0, 2].get_position(), axes[1, 5].get_position()
    x0, x1 = tl.x0 + 0.8 / W, br.x1 - 0.03 / W
    y0, y1 = br.y0 + 0.6 / H, tl.y1 - 0.03 / H
    draw_sfh(fig.add_axes((x0, y0, x1 - x0, y1 - y0)), SSFR, FS)
    steps = [Patch(color=c, label=lab) for lab, c in RUNS.values()]
    cats = [Line2D([], [], color="k", ls=ls, lw=0.8, label=c) for c, ls in CATALOG.items()]
    # two columns, filled top to bottom: steps 1 and 2, then 3 and 4, then the catalogues
    handles = [steps[0], steps[2], cats[0], steps[1], steps[3], cats[1]]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2,
               frameon=False, fontsize=FS)  # fmt: skip
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"corners_case2.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
print(f"wrote {OUT / 'corners_case2.pdf'}")
