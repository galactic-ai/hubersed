"""Figures and tables of the pocoMC model ladder of 39627770174637084.

QUESTION: how do the fit and the posterior change along the ladder of fit.py?
HYPOTHESIS: none fixed. Steps 3 and 4 share pixels and compare by chi2 and log Z.
INPUTS: step<step>/{fit.h5,predict.npz,pmc_final.state} of fit.py, the DR10 cutout and the MIST2
metallicities of 2026-11-01_poco_repeats/mist2_zh.py.
SEED: none here (posterior draws in fit.py predict, seed 0).
COMMAND: ``SPS_HOME=<fsps> uv run --no-sync python
experiments/2026-11-07_emline_ladder_39627770174637084/analysis.py``.
RESULT: ML chi2 / n_pix is 10424.6 / 4448, 11930.2 / 5597, 9902.7 / 5597, 6680.4 / 5443 and
6276.2 / 5443 for paper steps 1-5. The line model moves log Zgas from -0.75 to 0.02. Paper step 5
gives 0.01 +- 0.02, [N/O] -0.42 +- 0.02 and surviving log M* 8.55 +- 0.03.
Assumptions: step 6 fits the recoadd, so it differs from step 5 in the data too.
FIGURES: ladder.png, windows.png, corners_case1_{main,all}.{pdf,png}, and the tables
ladder_table.txt and corner_summary.txt. They use the paper numbers 1-5 for fit steps 1, 3, 4, 5
and 6.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from hubersed.fitting.pocomc_fits import load_fit
from hubersed.io.desi import load_spectrum
from hubersed.mocks.priors import ubersed_params
from hubersed.paths import PATHS
from hubersed.plotting.corners import corner_figure, drop_edge_ticks, mark_value, ssfr_inset
from hubersed.plotting.spectra import (
    EMISSION_LINES,
    LADDER_COLOURS,
    add_cutout,
    ladder_figure,
    windows_figure,
)
from hubersed.plotting.style import use_apj_style

TID = 39627770174637084
OUT = PATHS["RESULTS"] / "2026-11-07_emline_ladder_39627770174637084"
LABELS = {  # fit step: paper label
    1: "1 MILES",
    3: "2 C3K ER, median LSF",
    4: "3 C3K ER + R matrix",
    5: "4 C3K ER + R matrix + line model",
    6: "5 as 4, recoadd",
}
COLOURS = dict(zip(LABELS, LADDER_COLOURS, strict=True))
CORNER_STEPS = (1, 4, 5, 6)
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
use_apj_style()
z = float(load_spectrum(TID).redshift.value)

# For Z*/Zsun
mist = np.loadtxt(PATHS["RESULTS"] / "2026-11-01_poco_repeats" / "mist2_zh.txt", skiprows=1,
                  comments="[")  # fmt: skip
feh, zmet = mist[mist[:, 1] == 0][:, [0, 3]].T  # no step frees [alpha/Fe]

pred, logz, draws, ssfr = (
    dict(zip(LABELS, x, strict=True))
    for x in zip(*(load_fit(OUT / f"step{s}") for s in LABELS), strict=True)
)
for d in draws.values():
    d["logz_zsun"] = np.interp(d["logzsol"], feh, np.log10(zmet / zmet[feh == 0]))

# %% model ladder, and line windows of the steps fitted to the DR1 coadd
steps = {
    s: {k: pred[s][k] for k in ("wave", "flux", "unc", "mask")}
    | {"z": z, "model": pred[s]["spec_ml"], "color": COLOURS[s], "label": LABELS[s]}
    for s in LABELS
}

fig, ax = ladder_figure(list(steps.values()), EMISSION_LINES)
ax[0].set_ylim(0, np.nanpercentile(ax[0].lines[0].get_ydata(), 99.5))  # strongest lines run off
add_cutout(ax[0], plt.imread(OUT / "cutouts" / f"{TID}.jpg"), rect=(0.885, 0.64, 0.11, 0.34))
fig.savefig(OUT / "ladder.png", dpi=150, bbox_inches="tight")
fig, _ = windows_figure([steps[s] for s in (1, 3, 4, 5)], data_label="DESI DR1 coadd")
fig.savefig(OUT / "windows.png", dpi=130, bbox_inches="tight", pad_inches=0.02)

# %% tables: log Z and chi2, median [16, 84] of every parameter
rows = ["step | log Z | ML chi2 / n_pix"]

for s, label in LABELS.items():
    chi2, n_pix = float(pred[s]["chi2_ml"]), int(pred[s]["n_pix"])
    rows.append(f"{label} | {logz[s][0]:.2f} +- {logz[s][1]:.2f} | {chi2:.1f} / {n_pix}")
(OUT / "ladder_table.txt").write_text("\n".join(rows) + "\n")

rows = ["quantity | " + " | ".join(LABELS.values()) + "  (median [16, 84])"]
for name in dict.fromkeys(n for d in draws.values() for n in d.colnames):
    q = [
        np.percentile(d[name], (50, 16, 84)) if name in d.colnames else None for d in draws.values()
    ]
    cells = ("-" if x is None else "{:.3f} [{:.3f}, {:.3f}]".format(*x) for x in q)
    rows.append(f"{name} | " + " | ".join(cells))
(OUT / "corner_summary.txt").write_text("\n".join(rows) + "\n")


# %% corners: five quantities for the text, all ten for the appendix
params = ubersed_params(z, sigma_floor=10.0)
edge_line = dict(color="0.5", ls="--", lw=0.8)
colours = [COLOURS[s] for s in CORNER_STEPS]
main = {
    n: (GAS | STARS)[n] for n in ("gas_logz", "gas_logno", "gas_logu", "gas_lognH", "logz_zsun")
}

for stem, names, size, block, pad, layout in (
    ("corners_case1_main", main, 12, ((0, 2), (1, 4)), (0.85, 0.6),
     dict(margins=(0.75, 0.8, 0.8), gap=0.03, labelpad=0.12)),
    ("corners_case1_all", GAS | STARS, 10, ((0, 4), (2, 9)), (0.75, 0.5),
     dict(margins=(0.95, 1.0, 0.04), gap=0.06, labelpad=0.2)),
):  # fmt: skip
    plt.rcParams.update({"xtick.labelsize": size, "ytick.labelsize": size})
    fig, axes = corner_figure(
        [draws[s] for s in CORNER_STEPS],
        names,
        colours,
        fontsize=size,
        tails={"t50": 0.01},
        **layout,
    )
    drop_edge_ticks(axes)

    for j, name in enumerate(names):  # prior edges inside the plotted range
        prior = params[name]["prior"].params if name in params else {}
        lo, hi = axes[-1, j].get_xlim()

        for value in (prior.get("mini", lo), prior.get("maxi", hi)):
            if lo < value < hi:
                mark_value(axes, j, value, **edge_line)

    ssfr_inset(fig, axes, block, [ssfr[s] for s in CORNER_STEPS], colours, pad=pad, fontsize=size)

    handles = [Patch(color=COLOURS[s], label=LABELS[s]) for s in CORNER_STEPS]
    edge = Line2D([], [], **edge_line, label="prior edge")

    if names is main:  # above the figure, the steps in pairs
        place = dict(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2)
        handles = [*handles[0::2], edge, *handles[1::2]]
    else:  # in an empty panel below the inset
        cell = axes[3, 5].get_position()
        place = dict(loc="upper left", bbox_to_anchor=(cell.x0, cell.y1))
        handles.append(edge)

    fig.legend(handles=handles, frameon=False, fontsize=size, **place)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.02)
