"""Figures and tables of the emission-line ladder of 39627770174637084.

QUESTION: how do the fit and the posterior change along ladder steps 1-4 (MILES, C3K HR, C3K ER with
Gaussian LSF, own R) and refit steps 9-10 (line model, recoadd)?
HYPOTHESIS: none fixed. Steps 3 and 4 share pixels and compare by chi2 and log Z.
INPUTS: results/2026-11-07_emline_ladder_39627770174637084/<STEM>/predict.npz (fit.py predict),
<STEM>.h5 (fit.py run), pmc_final.state and mfrac.npz (mfrac.py).
SEED: none here (posterior draws in fit.py predict and mfrac.py, seed 0).
COMMAND: ``SPS_HOME=<fsps> uv run --no-sync python
experiments/2026-11-07_emline_ladder_39627770174637084/analysis.py``.
RESULT: pending a rerun without the retired steps 5-8.
Assumptions: step 10 fits the recoadd, so it differs from step 9 in the data too.
FIGURES: ladder.png, windows.png, ladder_table.txt,
corners_case1_{main,all}.pdf and corner_summary.txt (after sfh_derived.py) in
results/2026-11-07_emline_ladder_39627770174637084/. The figures use the paper numbering: steps 1,
3, 4 and refit steps 9, 10 (2026-11-25_emline_masked_broad) are paper steps 1-5; step 2 is left out.
The corner masses move from the fits' WMAP9 distance to Planck18 (planck18_mass_shift).
"""

# %%
import importlib.util
from pathlib import Path

import astropy.units as u
import corner
import dill
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from prospect.io.read_results import results_from

from hubersed.conversion import to_flambda
from hubersed.io.desi import load_spectrum
from hubersed.paths import PATHS
from hubersed.plotting.sfh import LOOKBACK_LABEL, plot_ssfr
from hubersed.plotting.spectra import EMISSION_LINES, LADDER_COLOURS, add_cutout, ladder_figure
from hubersed.plotting.style import use_apj_style
from hubersed.sps.config import build_continuum_model, build_full_cue_model
from hubersed.sps.utils import planck18_mass_shift

TID = 39627770174637084
OUT = PATHS["RESULTS"] / "2026-11-07_emline_ladder_39627770174637084"
STEPS = {  # step: (stem, label, colour); colours of the 11-01 ladder
    1: ("step1_dr1_miles_zeroed_cue_neff1024", "1 MILES", "#b2182b"),
    2: ("step2_dr1_c3khr_degraded_cue_neff1024", "2 C3K HR (degraded)", "#2166ac"),
    3: ("step3_dr1_median_cue_neff1024", "3 C3K ER, median LSF", "#1b7837"),
    4: ("step4_dr1_rmatrix_cue_neff1024", "4 C3K ER + R matrix", "#762a83"),
}
REFIT = PATHS["RESULTS"] / "2026-11-25_emline_masked_broad"
REFIT_STEPS = {  # step 4 plus the line model of 2026-11-25_emline_masked_broad
    9: ("step9_dr1_masked_broad_neff1024", "9 as 4 + line model", "#1b9e77"),
    10: ("step10_recoadd_masked_broad_neff1024", "10 as 9, recoadd", "#e66101"),
}
ALL_STEPS = STEPS | REFIT_STEPS
# the figures show the paper ladder: steps 1, 3, 4 and the refit steps 9, 10 as paper steps 1-5
# (the paper drops the degraded C3K HR step 2); the tables keep all steps. Colours are the
# colour-blind-safe Okabe-Ito set, chosen so that no two similar colours share a panel.
FIG_STEPS = {
    1: (STEPS[1][0], "1 MILES", LADDER_COLOURS[0]),
    3: (STEPS[3][0], "2 C3K ER, median LSF", LADDER_COLOURS[1]),
    4: (STEPS[4][0], "3 C3K ER + R matrix", LADDER_COLOURS[2]),
    9: (REFIT_STEPS[9][0], "4 C3K ER + R matrix + line model", LADDER_COLOURS[3]),
    10: (REFIT_STEPS[10][0], "5 as 4, recoadd", LADDER_COLOURS[4]),
}


def step_dir(s):
    """Return the results folder of step ``s``."""
    return (OUT if s in STEPS else REFIT) / ALL_STEPS[s][0]


# line windows of +-VMAX about each line centre (rest vacuum A, $SPS_HOME/data/emlines_info.dat), for
# the lines every step fits; steps 9-10 mask [OI], [SII] and the auroral lines. [OII] is centred on the
# midpoint of its doublet
WINDOWS = {
    r"[O\,\textsc{ii}]\,$\lambda\lambda$3726, 3729": 0.5 * (3727.118 + 3730.1188),
    r"[Ne\,\textsc{iii}]\,$\lambda$3869": 3869.9172,
    r"H$\beta$": 4862.7629,
    r"[O\,\textsc{iii}]\,$\lambda$5007": 5008.3137,
    r"H$\alpha$": 6564.7229,
    r"[N\,\textsc{ii}]\,$\lambda$6584": 6585.3687,
}
VMAX = 500.0  # km/s, the half-width over which steps 9-10 mask the weak lines
WINDOW_STEPS = (1, 3, 4, 9)  # paper steps 1-4, all fit to the DR1 coadd


def load_module(name, path):
    """Return the module at ``path``."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ladder = load_module(
    "ladder_plot_1101",
    Path(__file__).resolve().parents[1] / "2026-11-01_poco_repeats" / "ladder_plot.py",
)
ladder.CUTOUTS = OUT / "cutouts"  # cache this target's cutout here, not in 11-01's results
use_apj_style()
z = float(load_spectrum(TID).redshift.value)


def flam(wave, maggies):
    """Return maggies as DESI flux density, 1e-17 erg/s/cm^2/A."""
    return to_flambda(wave * u.AA, np.asarray(maggies, float) * u.mgy).value


# %% load what exists
pred, post, logz = {}, {}, {}
for s, (stem, _, _) in ALL_STEPS.items():
    d = step_dir(s)
    if (d / "predict.npz").exists():
        pred[s] = dict(np.load(d / "predict.npz", allow_pickle=True))
    if (d / f"{stem}.h5").exists():
        res, _, _ = results_from(str(d / f"{stem}.h5"))
        labels = []
        for name in res["chain"].dtype.names:  # vector parameters become name_1 ... name_n
            n = int(np.prod(res["chain"].dtype[name].shape or (1,)))
            labels += [name] if n == 1 else [f"{name}_{i + 1}" for i in range(n)]
        post[s] = (res["unstructured_chain"], res["weights"] / res["weights"].sum(), labels)
    if (d / "pmc_final.state").exists():
        with open(d / "pmc_final.state", "rb") as f:
            st = dill.load(f)
        logz[s] = (float(st["logz"]), float(st["logz_err"]))
print("predict:", sorted(pred), "posterior:", sorted(post), "log Z:", sorted(logz))
wave0 = pred[min(pred)]["wave"]
for s, p in pred.items():
    assert np.allclose(p["wave"], wave0), f"step {s} is on another grid"
    p["rest"] = p["wave"] / (1 + z)
    p["chi"] = np.where(p["mask"], p["chi_ml"], np.nan)

# %% model ladder, as 2026-11-01_poco_repeats/ladder_plot.py
steps = []
for s, (_, label, colour) in FIG_STEPS.items():
    if s not in pred:
        print(f"{label:36s} not run yet")
        continue
    p = pred[s]
    print(f"{label:36s} chi2 {float(p['chi2_ml']):8.1f} on {int(p['n_pix'])} px")
    step = {k: p[k] for k in ("wave", "flux", "unc", "mask")}
    steps.append(step | {"z": z, "model": p["spec_ml"], "color": colour, "label": label})
fig, ax = ladder_figure(steps, EMISSION_LINES)
ax[0].set_ylim(0, np.nanpercentile(ax[0].lines[0].get_ydata(), 99.5))  # strongest lines run off
add_cutout(ax[0], ladder.cutout(TID), rect=(0.885, 0.64, 0.11, 0.34))
fig.savefig(OUT / "ladder.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# %% line windows, as 2026-10-18_issue14_figures windows_figure: each step against its own data, all
# of them the DR1 coadd, which is drawn from the newest window step
wtop = max(s for s in WINDOW_STEPS if s in pred)
wp = pred[wtop]
wrest = wp["rest"]
wdata = np.where(wp["mask"], flam(wp["wave"], wp["flux"]), np.nan)
C_KMS = 299792.458
fig, ax = plt.subplots(2, len(WINDOWS), figsize=(3.0 * len(WINDOWS), 5.4), sharex="col",
                       gridspec_kw={"height_ratios": [3, 1.3], "hspace": 0.04, "wspace": 0.22})  # fmt: skip
for i, (title, centre) in enumerate(WINDOWS.items()):
    # draw a little past the edges so the curves reach them; chi2/N uses |v| <= VMAX only
    v = C_KMS * (wrest / centre - 1)
    win = np.abs(v) <= VMAX + 80
    ax[0, i].plot(v[win], wdata[win], color="0.2", lw=1.6)
    handles = []
    for s, (_, _, colour) in FIG_STEPS.items():
        if s not in pred or s not in WINDOW_STEPS:
            continue
        r = pred[s]
        vs = C_KMS * (r["rest"] / centre - 1)
        w = np.abs(vs) <= VMAX + 80
        m = (np.abs(vs) <= VMAX) & r["mask"]
        if not m.any():
            continue
        c2n = float(np.sum(r["chi"][m] ** 2) / m.sum())
        (h,) = ax[0, i].plot(vs[w], np.where(r["mask"][w], flam(r["wave"][w], r["spec_ml"][w]), np.nan),
                             color=colour, lw=1.1, label=rf"$\chi^2/N$ = {c2n:.1f}")  # fmt: skip
        handles.append(h)
        ax[1, i].plot(vs[w], r["chi"][w], color=colour, lw=0.9)
    ax[0, i].set_xlim(-VMAX, VMAX)
    ax[0, i].set_title(title, fontsize=14, pad=4)
    ylo, yhi = ax[0, i].get_ylim()
    ax[0, i].set_ylim(ylo, ylo + 1.35 * (yhi - ylo))  # room for the chi2 legend above the lines
    ax[0, i].legend(handles=handles, frameon=False, fontsize=10, loc="upper left")
    for h in (-2, 2):
        ax[1, i].axhline(h, color="0.3", ls=":", lw=0.8)
    ax[1, i].axhline(0, color="0.3", lw=0.6)
    ax[1, i].set_ylim(-5, 5)
    ax[1, i].set_yticks([-4, -2, 0, 2, 4])
    ax[1, i].set_xlabel(r"velocity [km s$^{-1}$]", fontsize=12)
ax[0, 0].set_ylabel(r"$f_\lambda$ [$10^{-17}$ erg s$^{-1}$ cm$^{-2}$ $\AA^{-1}$]", fontsize=13)
ax[1, 0].set_ylabel(r"$\chi$", fontsize=13)
shown = [s for s in FIG_STEPS if s in pred and s in WINDOW_STEPS]
handles = [plt.Line2D([], [], color="0.2", lw=2)] + [
    plt.Line2D([], [], color=FIG_STEPS[s][2], lw=3) for s in shown
]
names = ["DESI DR1 coadd"] + [FIG_STEPS[s][1] for s in shown]
fig.legend(handles, names, loc="lower center", bbox_to_anchor=(0.5, 0.9), ncol=5, fontsize=13,
           frameon=False, columnspacing=1.2, handlelength=1.6)  # fmt: skip
fig.savefig(OUT / "windows.png", dpi=130, bbox_inches="tight", pad_inches=0.02)
plt.close(fig)


# %% table: log Z, chi2, posterior medians and 16/84
def wquantile(x, w, q):
    """Return weighted quantiles ``q`` of ``x``."""
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return np.interp(q, c / c[-1], x[o])


def column(s, name):
    """Return the samples of ``name`` in step ``s``, or None if the step does not fit it."""
    chain, _, labels = post[s]
    return chain[:, labels.index(name)] if name in labels else None


lines = ["step | log Z | ML chi2 / n_pix"]
for s, (_, label, _) in ALL_STEPS.items():
    lz = f"{logz[s][0]:.2f} +- {logz[s][1]:.2f}" if s in logz else "-"
    ch = f"{float(pred[s]['chi2_ml']):.1f} / {int(pred[s]['n_pix'])}" if s in pred else "-"
    lines.append(f"{label} | {lz} | {ch}")
lines += [
    "",
    "parameter | " + " | ".join(ALL_STEPS[s][1] for s in sorted(post)) + "  (median [16, 84])",
]
all_names = []
for s in sorted(post):
    all_names += [n for n in post[s][2] if n not in all_names]
for name in all_names:
    cells = []
    for s in sorted(post):
        x = column(s, name)
        if x is None:
            cells.append("-")
            continue
        q = wquantile(x, post[s][1], [0.16, 0.5, 0.84])
        cells.append(f"{q[1]:.4g} [{q[0]:.4g}, {q[2]:.4g}]")
    lines.append(f"{name} | " + " | ".join(cells))
(OUT / "ladder_table.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines[: 2 + len(ALL_STEPS)]))

# %% corners of steps 1, 4 and refit steps 9, 10 (paper steps 1, 3, 4, 5); 68 and 95% contours, every step
# overlaid. All quantities use the 1000 draws of mfrac.py, which carry the surviving mass, with t50 and
# sSFR10 from sfh_derived.py. log Z*/Zsun is the MIST2 log10(Z/Zsun) at [Fe/H] = logzsol and
# [alpha/Fe] = 0 (fixed or absent in every step), as 2026-11-01_poco_repeats/derived.py. Grey dashed
# lines are prior edges inside the plotted range, for fitted parameters only. Catalogue masses are not
# drawn. The t50 axis spans its 1-99% range, as the case-2 corner. The main corner
# holds five quantities in 12 pt text; the appendix corner holds every quantity in 10 pt text.
CORNER_STEPS = (1, 4, 9, 10)  # drawn in this order, later steps on top
CORNER_LABELS = {s: FIG_STEPS[s][1:] for s in CORNER_STEPS}
GAS = {
    "gas_logz": r"$\log Z_{\rm gas}/Z_\odot$",
    "gas_logno": r"[N/O]",
    "gas_logu": r"$\log U$",
    "gas_lognH": r"$\log n_{\rm H}$",
    "gas_logco": r"[C/O]",
}
STARS = {
    "logz_zsun": r"$\log Z_\star/Z_\odot$",
    "logmass_surv": r"$\log M_\star/M_\odot$",
    "dust2": r"$\tau_2$",
    "t50": r"$t_{50}$ [Gyr]",
    "log_ssfr10": r"$\log {\rm sSFR}_{10}$",
}
MAIN = {n: GAS[n] for n in ("gas_logz", "gas_logno", "gas_logu", "gas_lognH")} | {
    "logz_zsun": STARS["logz_zsun"]
}
SUMMARY = GAS | STARS | {"dust_ratio": r"$\tau_1/\tau_2$"}  # tau_1/tau_2 is quoted in the text only
TAIL = {"t50": 0.01}  # axis quantiles of these quantities; 0.001 for the others
EDGE = dict(color="0.5", ls="--", lw=0.8)
N_BINS = 30
hist = load_module(
    "ladder_hist_1101",
    Path(__file__).resolve().parents[1] / "2026-11-01_poco_repeats" / "ladder_hist.py",
)
logz_zsun, _ = hist.mist2_logz(PATHS["RESULTS"] / "2026-11-01_poco_repeats" / "mist2_zh.txt")
cont_model, cont_tmpl = build_continuum_model(z)
_, prior_tmpl = build_full_cue_model(cont_tmpl, cont_model.theta, cont_model)


def prior_edges(name):
    """Return the prior bounds of ``name``, or none for a derived quantity."""
    if name not in prior_tmpl:
        return ()
    params = prior_tmpl[name]["prior"].params
    return tuple(params[k] for k in ("mini", "maxi") if k in params)


def corner_samples(s, names):
    """Return the mfrac.py draws of ``names`` in step ``s`` and their equal weights."""
    chain, _, labels = post[s]
    mf, der = np.load(step_dir(s) / "mfrac.npz"), np.load(step_dir(s) / "sfh_derived.npz")
    assert np.array_equal(mf["index"], der["index"]), "sfh_derived.npz is from other draws"
    idx = mf["index"]

    def col(n):
        if n == "logmass_surv":
            return mf["logmass_surv"] + planck18_mass_shift(z)  # the fits used WMAP9 distances
        if n in ("t50", "log_ssfr10"):
            return der[n]
        if n == "logz_zsun":
            afe = chain[idx, labels.index("afe")] if "afe" in labels else 0.0
            return logz_zsun(chain[idx, labels.index("logzsol")], afe)
        return chain[idx, labels.index(n)]

    return np.column_stack([col(n) for n in names]), np.full(len(idx), 1 / len(idx))


def draw_corner(fig, names, steps, size, labelpad):
    """Draw the corner of ``names`` for ``steps`` into ``fig``; return True if a prior edge shows."""
    samp = {s: corner_samples(s, list(names)) for s in steps}
    ranges = []
    for j, n in enumerate(names):
        tail = TAIL.get(n, 0.001)
        lo = min(wquantile(x[:, j], w, tail) for x, w in samp.values())
        hi = max(wquantile(x[:, j], w, 1 - tail) for x, w in samp.values())
        ranges.append((lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo)))
        if n in TAIL:
            a, b = ranges[-1]
            out = {s: int(np.sum((x[:, j] < a) | (x[:, j] > b))) for s, (x, _) in samp.items()}
            print(f"{n} axis {a:.2f}-{b:.2f}; draws outside it: {out}")
    for s in steps:
        x, w = samp[s]
        corner.corner(x, weights=w, range=ranges, labels=list(names.values()),
                      color=CORNER_LABELS[s][1], fig=fig, bins=N_BINS, smooth=1.0, smooth1d=1.0,
                      levels=(0.68, 0.95), fill_contours=True, plot_datapoints=False,
                      plot_density=False, max_n_ticks=2,
                      labelpad=labelpad, label_kwargs={"fontsize": size})  # fmt: skip
    k = len(names)
    axes = np.array(fig.axes).reshape(k, k)
    for i in range(k):
        axes[i, i].relim()
        axes[i, i].autoscale(axis="y")
        axes[i, i].set_ylim(bottom=0)
    # on the outer axes, drop ticks within 8% of the upper edge so labels at shared edges cannot touch
    for ax, axis in [(axes[k - 1, j], "x") for j in range(k)] + [
        (axes[i, 0], "y") for i in range(1, k)
    ]:
        lo, hi = ax.get_xlim() if axis == "x" else ax.get_ylim()
        ticks = ax.get_xticks() if axis == "x" else ax.get_yticks()
        keep = [t for t in ticks if lo <= t <= hi - 0.08 * (hi - lo)]
        (ax.set_xticks if axis == "x" else ax.set_yticks)(keep)
    edge_drawn = False
    for j, n in enumerate(names):
        marks = [(e, EDGE) for e in prior_edges(n) if ranges[j][0] < e < ranges[j][1]]
        edge_drawn |= bool(marks)
        for v, style in marks:
            for i in range(j, k):
                axes[i, j].axvline(v, **style)
            for c in range(j):
                axes[j, c].axhline(v, **style)
    return edge_drawn


def have_draws(steps):
    """Return the steps with a posterior, an mfrac.npz and an sfh_derived.npz."""
    return tuple(s for s in steps if s in post and (step_dir(s) / "mfrac.npz").exists()
                 and (step_dir(s) / "sfh_derived.npz").exists())  # fmt: skip


# median [16, 84] of every corner quantity of every step, for the text
have = have_draws(CORNER_STEPS)
samp = {s: corner_samples(s, list(SUMMARY)) for s in have}
rows = [
    "quantity | " + " | ".join(CORNER_LABELS[s][0] for s in CORNER_STEPS) + "  (median [16, 84])"
]
for j, n in enumerate(SUMMARY):
    cells = []
    for s in CORNER_STEPS:
        if s not in samp:
            cells.append("-")
            continue
        q = wquantile(samp[s][0][:, j], samp[s][1], [0.16, 0.5, 0.84])
        cells.append(f"{q[1]:.3f} [{q[0]:.3f}, {q[2]:.3f}]")
    rows.append(f"{n} | " + " | ".join(cells))
(OUT / "corner_summary.txt").write_text("\n".join(rows) + "\n")
print("\n".join(rows))


def draw_sfh(ax, steps, size):
    """Draw the median and 16-84% sSFR per age bin of ``steps`` into ``ax``, as the case-2 corner."""
    for i, s in enumerate(steps):
        d = np.load(step_dir(s) / "sfh_derived.npz")
        edges, ssfr = d["edges_gyr"], 10 ** d["log_ssfr_bins"]
        lo, med, hi = np.percentile(ssfr, [16, 50, 84], axis=0)
        label, colour = CORNER_LABELS[s]
        ax.stairs(hi, edges, baseline=lo, fill=True, color=colour, alpha=0.25, lw=0)
        guides = {} if i == 0 else {"guides": ()}  # the 10 and 100 Myr guides once
        kw = {"color": colour, "lw": 1.5, "baseline": None}  # no drop to zero at the ends
        plot_ssfr(ax, edges, med, label=label, ssfr_kw=kw, **guides)
    ax.get_legend().remove()
    ax.set_xlabel(LOOKBACK_LABEL, fontsize=size)
    ax.yaxis.label.set_size(size)
    print(f"sSFR inset: x {ax.get_xlim()}, y {ax.get_ylim()} (autoscaled)")


# the main corner (five quantities, tight margins) and the appendix corner (every quantity), full
# width, each with the sSFR inset in an empty block of its upper triangle; margins in inches
LAYOUTS = {  # name: (quantities, text pt, left, bottom, top, panel gap, label pad)
    "corners_case1_main": (MAIN, 12, 0.75, 0.8, 0.8, 0.03, 0.12),
    "corners_case1_all": (GAS | STARS, 10, 0.95, 1.0, 0.04, 0.06, 0.2),
}
W, RIGHT = 7.1, 0.02
INSETS = {  # name: top-left and bottom-right cells of the inset block, the legend spot
    "corners_case1_main": ((0, 2), (1, 4), "above"),  # TOP holds the legend
    "corners_case1_all": ((0, 4), (2, 9), (3, 5)),
}
for stem, (names, size, left, bottom, top, gap, pad) in LAYOUTS.items():
    if not have:
        print(f"{stem}: no step yet")
        continue
    with plt.rc_context({"xtick.labelsize": size, "ytick.labelsize": size}):
        h = bottom + (W - left - RIGHT) + top
        fig = plt.figure(figsize=(W, h))
        edges = draw_corner(fig, names, have, size, pad)
        fig.subplots_adjust(left=left / W, right=1 - RIGHT / W, bottom=bottom / h, top=1 - top / h,
                            wspace=gap, hspace=gap)  # fmt: skip
        handles = [Patch(color=CORNER_LABELS[s][1], label=CORNER_LABELS[s][0]) for s in have]
        handles += [Line2D([], [], **EDGE, label="prior edge")] if edges else []
        # the sSFR inset fills its block with its labels inside; the legend goes to an empty cell
        # below it or above the figure in two columns, steps in pairs
        (r0, c0), (r1, c1), spot = INSETS[stem]
        k = len(names)
        axes = np.array(fig.axes).reshape(k, k)
        tl, br = axes[r0, c0].get_position(), axes[r1, c1].get_position()
        ml, mb = (0.85, 0.6) if size >= 12 else (0.75, 0.5)
        x0, x1 = tl.x0 + ml / W, br.x1 - 0.03 / W
        y0, y1 = br.y0 + mb / h, tl.y1 - 0.03 / h
        draw_sfh(fig.add_axes((x0, y0, x1 - x0, y1 - y0)), have, size)
        ncol = 1
        if spot == "above":
            anchor = dict(loc="upper center", bbox_to_anchor=(0.5, 1.0))
            ncol, n = 2, len(have)
            handles = handles[:n][0::2] + handles[n:] + handles[:n][1::2]
        else:
            cell = axes[spot].get_position()
            anchor = dict(loc="upper left", bbox_to_anchor=(cell.x0, cell.y1))
        fig.legend(handles=handles, frameon=False, fontsize=size, ncol=ncol, **anchor)
        name = stem + ("" if have == CORNER_STEPS else "_partial")
        for ext in ("pdf", "png"):
            fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        print(f"wrote {name}.pdf with steps {have}")
