"""BPT diagrams of all baseline outliers.

QUESTION: where do the 3,916 baseline outliers sit in the three BPT diagrams?
INPUTS: outliers.tsv, baseline_tags.tsv, review_105.tsv, FastSpecFit v4.0.
COMMAND: ``uv run python experiments/2026-12-23_outlier_analysis/bpt.py``.
RESULT: [NII] panel 2,897 with S/N >= 3 in all lines: 2,780 star-forming, 84 composite, 33 above
    Kewley+01. 955 grey, 629 of them off the axes (585 have a line fitted at zero). 64 have no place.
Assumptions: narrow-line fluxes of FastSpecFit. A galaxy needs a positive flux in all lines of a panel.
FIGURES: bpt.pdf. Grey points have a line below S/N 3 in that panel. The 33 above Kewley+01 in [NII]
    are large in all panels, with the colour of their tag, and open where a line is below S/N 3.
"""

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.table import Table

from hubersed.paths import PATHS
from hubersed.plotting.style import use_apj_style

OUT = PATHS["RESULTS"] / "2026-12-23_outlier_analysis"
COLORS = {"early_type": "C3", "agn": "C4", "liner": "C2", "data": "k", "other tags": "C1"}
LINES = ("HBETA", "OIII_5007", "HALPHA", "NII_6584", "SII_6716", "SII_6731", "OI_6300")

# %% Line fluxes and errors of the outliers
t = Table.read(PATHS["RESULTS"] / "2026-12-14_ubersed_mocks" / "outliers.tsv", format="ascii.tab")
ids = t["target_id"][t["baseline"].filled("") != ""]
with fits.open(PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits") as h:
    keep = np.isin(h["METADATA"].data["TARGETID"], ids)
    lines, target_id = h["FASTSPEC"].data[keep], h["METADATA"].data["TARGETID"][keep]
assert len(lines) == len(ids)
flux = {n: lines[f"{n}_FLUX"].astype(float) for n in LINES}
with np.errstate(divide="ignore"):
    err = {n: 1 / np.sqrt(lines[f"{n}_FLUX_IVAR"].astype(float)) for n in LINES}
flux["SII"] = flux["SII_6716"] + flux["SII_6731"]
err["SII"] = np.hypot(err["SII_6716"], err["SII_6731"])
tags = {}
for name in ("baseline_tags.tsv", "review_105.tsv"):
    table = Table.read(OUT / name, format="ascii.tab")
    tags |= dict(table["target_id", "kind"].iterrows())
kind = np.array([tags.get(i, "") for i in target_id.tolist()])


def curve(x, a, x0, b):
    """Demarcation a / (x - x0) + b, minus infinity to the right of x0."""
    return np.where(x < x0, a / np.minimum(x - x0, -1e-9) + b, -np.inf)


# %% Panels: line, Kewley+01 curve, Seyfert-LINER line (Cid Fernandes+10 for [NII], Kewley+06), x range
panels = [
    ("NII_6584", (0.61, 0.47, 1.19), (1.01, 0.48), r"log [N\,II] $\lambda$6584 / H$\alpha$", (-2.2, 0.9)),
    ("SII", (0.72, 0.32, 1.30), (1.89, 0.76), r"log [S\,II] $\lambda\lambda$6716,6731 / H$\alpha$", (-2.0, 0.9)),
    ("OI_6300", (0.73, -0.59, 1.33), (1.18, 1.30), r"log [O\,I] $\lambda$6300 / H$\alpha$", (-3.2, 0.6)),
]  # fmt: skip
use_apj_style()
fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.8), sharey=True, layout="constrained")
for ax, (line, kewley, (slope, zero), label, xlim) in zip(axes, panels, strict=True):
    used = ("HBETA", "OIII_5007", "HALPHA", line)
    ok = np.all([(flux[n] > 0) & np.isfinite(err[n]) for n in used], axis=0)
    good = ok & np.all([flux[n] >= 3 * err[n] for n in used], axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        x, y = np.log10(flux[line] / flux["HALPHA"]), np.log10(flux["OIII_5007"] / flux["HBETA"])
    for sel, color, name in (
        (ok & ~good, "0.7", "a line below S/N 3"),
        (good, "#9ecae1", r"all lines S/N $\geq$ 3"),
    ):
        ax.plot(x[sel], y[sel], ".", ms=2, mew=0, color=color, rasterized=True, label=name)
    grid = np.linspace(*xlim, 3000)
    kew = curve(grid, *kewley)
    ax.plot(grid[grid < kewley[1]], kew[grid < kewley[1]], "k-", lw=1, label="Kewley et al. (2001)")
    right = slope * grid + zero > kew
    if line == "NII_6584":
        left = grid < 0.05
        ax.plot(
            grid[left],
            curve(grid[left], 0.61, 0.05, 1.3),
            "k--",
            lw=1,
            label="Kauffmann et al. (2003)",
        )
        ax.plot(
            grid[right], slope * grid[right] + zero, "k:", lw=1, label="Cid Fernandes et al. (2010)"
        )
    else:
        ax.plot(
            grid[right],
            slope * grid[right] + zero,
            "-",
            color="0.4",
            lw=1,
            label="Kewley et al. (2006)",
        )
    ax.set(xlim=xlim, ylim=(-1.6, 1.6), xlabel=label)
    above, out = y > curve(x, *kewley), (np.abs(y) > 1.6) | (x < xlim[0]) | (x > xlim[1])
    if line == "NII_6584":
        marked = good & above
        group = np.where(np.isin(kind, list(COLORS)), kind, "other tags")
    for name, color in COLORS.items():
        mine = marked & (group == name)
        for sel, face, text in (
            (good, color, f"{name.replace('_', ' ')} ({mine.sum()})"),
            (ok & ~good, "none", None),
        ):
            ax.plot(
                x[sel & mine], y[sel & mine], "o", ms=3.5, mfc=face, mec=color, mew=0.7, label=text
            )
    print(
        line, "marked: open", (marked & ok & ~good).sum(), "not drawn", (marked & (~ok | out)).sum()
    )
    print(line, "S/N >= 3:", good.sum(), "grey:", (ok & ~good).sum(), "not possible:", (~ok).sum(),
          "| S/N >= 3 above Kewley+01:", (good & above).sum(), "| outside the axes, blue and grey:", (good & out).sum(), (ok & ~good & out).sum())  # fmt: skip
    if line == "NII_6584":
        print(
            "  between Kauffmann+03 and Kewley+01:",
            (good & ~above & (y > curve(x, 0.61, 0.05, 1.3))).sum(),
        )
        print(
            "  5-95% of x and y:",
            np.percentile(x[good], [0, 5, 95, 100]).round(2),
            np.percentile(y[good], [0, 5, 95, 100]).round(2),
        )
axes[0].set_ylabel(r"log [O\,III] $\lambda$5007 / H$\beta$")
handles = {k: v for ax in axes for v, k in zip(*ax.get_legend_handles_labels(), strict=True)}
fig.legend(
    handles.values(), handles.keys(), loc="outside upper center", ncols=3, markerscale=2, fontsize=6
)
fig.savefig(OUT / "bpt.pdf", dpi=300)
fig.savefig(OUT / "bpt.png", dpi=220)
