"""Corner of the continuum case 39633332836764152, in the design of the 11-07 case-1 corners.

One corner of the stellar and dust parameters with steps 1 (MILES), 4 (C3K ER + afe + R matrix, DR1)
and 5 (recoadd) overlaid. Each run uses the 1000 posterior draws of derived.py.
log Z*/Zsun is derived.py's MIST2 log10(Z/Zsun) at [Fe/H] = logzsol and the run's [alpha/Fe]
(0 for MILES). FSPS sets the MIST Z grid to 10^[Fe/H] zsol (sps_setup.f90), so logzsol is [Fe/H].
INPUTS: results/2026-11-01_poco_repeats/<TID>/derived/ draws_<RUN>.npz and fsps_<RUN>.npz;
FastSpecFit v4.0, CIGALE v1.2 and Li+26 in data/.
COMMAND: ``uv run --no-sync python experiments/2026-11-01_poco_repeats/case2_corners.py``.
OUTPUT: results/2026-11-01_poco_repeats/39633332836764152/corners_case2.pdf and .png.
"""

# %%
from pathlib import Path

import corner
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from hubersed.paths import PATHS
from hubersed.plotting.style import use_apj_style

TID = 39633332836764152
HERE = Path(__file__).resolve().parent
RES = PATHS["RESULTS"] / HERE.name
OUT = RES / str(TID)
RUNS = {  # derived.py run: label, colour of ladder_plot.py; drawn in this order
    "miles": ("1 MILES", "#b2182b"),
    "dr1": ("4 C3K ER + afe + R matrix", "#762a83"),
    "recoadd": ("5 as 4, recoadd", "#1b9e77"),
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
        "logmass_surv": d["post_logmass_formed"] + np.log10(f["post_mfrac"]),
        "logz_zsun": d["post_logz_zsun"],
        "sigma_smooth": d["post_sigma_smooth"],
        "t50": d["post_t50"],
        "dust2": th[:, labels.index("dust2")],
        "dust_index": th[:, labels.index("dust_index")],
    }


# %% catalog values, as experiments/2026-11-25_case2_caveats/catalogs.py
with fits.open(
    PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits", memmap=True
) as h:
    fs = h["SPECPHOT"].data
    i = int(np.flatnonzero(np.asarray(fs["TARGETID"], np.int64) == TID)[0])
    fsf_m, fsf_sig = float(fs["LOGMSTAR"][i]), float(fs["VDISP"][i])
with fits.open(PATHS["DATA"] / "cigale_dr1" / "IronPhysProp_v1.2.fits", memmap=True) as h:
    cg = h[1].data
    (j,) = np.flatnonzero((cg["TARGETID"] == TID) & (cg["PROGRAM"] == "bright"))
    m_cig, m_cig_err = float(cg["LOGM"][j]), float(cg["LOGM_ERR"][j])
with fits.open(PATHS["DATA"] / "LI26_VAC" / "BGS_catalog.fits", memmap=True) as h:
    zc, fr = h["ZCAT"].data, h["FIT_RES"].data
    (j,) = np.flatnonzero(zc["TARGETID"] == TID)
    li_m, li_sig = np.log10(float(np.ravel(fr["M"][j])[0])), float(np.ravel(fr["vd"][j])[0])
CATALOG = {"FastSpecFit": "--", "CIGALE": ":", "Li+26": "-."}  # catalog: line style
MARKS = {  # quantity: (value, catalog); CIGALE mass is drawn as a Gaussian in the 1D panel
    "logmass_surv": ((fsf_m, "FastSpecFit"), (m_cig, "CIGALE"), (li_m, "Li+26")),
    "sigma_smooth": ((fsf_sig, "FastSpecFit"), (li_sig, "Li+26")),
}
print(f"FastSpecFit log M {fsf_m:.3f}, sigma {fsf_sig:.1f}; CIGALE log M {m_cig:.3f} +- "
      f"{m_cig_err:.3f}; Li+26 log M {li_m:.3f}, sigma {li_sig:.1f}")  # fmt: skip

# %% posterior draws
SAMP = {run: samples(run) for run in RUNS}
for run, s in SAMP.items():
    q = {n: np.percentile(v, [16, 50, 84]) for n, v in s.items()}
    print(run, ", ".join(f"{n} {m:.3f} -{m - a:.3f} +{b - m:.3f}" for n, (a, m, b) in q.items()))
# axis ranges span these quantiles of the draws; t50 is cut to 1-99% (Nikhil, 2026-11-25)
TAIL = {"t50": 0.01}


def draw_corner(fig, names, runs, label_size=10, labelpad=0.0):
    """Draw the corner of ``names`` for every run in ``runs`` into ``fig``."""
    ranges = []
    for n in names:
        tail = TAIL.get(n, 0.001)
        lo = min(np.quantile(SAMP[r][n], tail) for r in runs)
        hi = max(np.quantile(SAMP[r][n], 1 - tail) for r in runs)
        extra = [v for v, _ in MARKS.get(n, ())]
        if n == "logmass_surv":
            extra += [m_cig - 2 * m_cig_err, m_cig + 2 * m_cig_err]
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
    for i in range(k):
        axes[i, i].relim()
        axes[i, i].autoscale(axis="y")
        axes[i, i].set_ylim(bottom=0)
    for j, n in enumerate(names):
        marks = [(v, "k", CATALOG[c]) for v, c in MARKS.get(n, ()) if c != "CIGALE"]
        if n == "logmass_surv":
            x = np.linspace(*ranges[j], 400)
            width = (ranges[j][1] - ranges[j][0]) / N_BINS
            pdf = np.exp(-0.5 * ((x - m_cig) / m_cig_err) ** 2) / (m_cig_err * np.sqrt(2 * np.pi))
            axes[j, j].plot(x, width * pdf, color="k", ls=CATALOG["CIGALE"], lw=0.8)
            marks += [(m_cig, "k", CATALOG["CIGALE"])]
        for v, colour, ls in marks:
            for i in range(j, k):
                if i == j and n == "logmass_surv" and v == m_cig:
                    continue  # the Gaussian above stands for CIGALE here
                axes[i, j].axvline(v, color=colour, ls=ls, lw=0.8)
            for c in range(j):
                axes[j, c].axhline(v, color=colour, ls=ls, lw=0.8)


# %% one full-width corner with the legend in its empty upper triangle
FS = 12  # every label, tick label and legend entry (Nikhil, 2026-11-25)
W, LEFT, RIGHT, BOTTOM, TOP = 7.1, 0.95, 0.02, 1.0, 0.04  # inches
k = len(NAMES)
box = W - LEFT - RIGHT
H = BOTTOM + box + TOP
use_apj_style()
with plt.rc_context({"xtick.labelsize": FS, "ytick.labelsize": FS}):
    fig = plt.figure(figsize=(W, H))
    draw_corner(fig, NAMES, list(RUNS), label_size=FS, labelpad=0.2)
    fig.subplots_adjust(left=LEFT / W, right=1 - RIGHT / W, bottom=BOTTOM / H, top=1 - TOP / H,
                        wspace=0.06, hspace=0.06)  # fmt: skip
    handles = [Patch(color=c, label=lab) for lab, c in RUNS.values()]
    handles += [Line2D([], [], color="k", ls=ls, lw=0.8, label=c) for c, ls in CATALOG.items()]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(1 - RIGHT / W, 1 - TOP / H),
               frameon=False, fontsize=FS)  # fmt: skip
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"corners_case2.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
print(f"wrote {OUT / 'corners_case2.pdf'}")
