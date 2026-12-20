"""Figures and tables of the pocoMC model ladder of 39633332836764152.

QUESTION: how do the fit and the posterior change along the ladder of fit.py?
HYPOTHESIS: none fixed. Steps 2 and 3 share pixels and compare by chi2 and log Z.
INPUTS: step<step>/{fit.h5,predict.npz,pmc_final.state} of fit.py, the DR10 cutout, mist2_zh.txt of
mist2_zh.py, and the masses and dispersions of FastSpecFit v4.0 and Li+26 in data/.
SEED: none here (posterior draws in fit.py predict, seed 0).
COMMAND: ``SPS_HOME=<fsps> uv run --no-sync python experiments/2026-11-01_poco_repeats/analysis.py``.
RESULT: ML chi2 / n_pix is 4417.7 / 4354, 4956.6 / 4822, 4946.7 / 4822 and 4889.2 / 4822. Free
[alpha/Fe] raises log Z by 3.94 +- 0.32. Step 4 gives [alpha/Fe] 0.20 +- 0.06 and surviving log M* 11.14.
Assumptions: step 4 fits the recoadd, so it differs from step 3 in the data too.
FIGURES: ladder.png, corners_case2.{pdf,png}, and the tables ladder_table.txt and corner_summary.txt.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import norm

from hubersed.fitting.pocomc_fits import load_fit
from hubersed.io.desi import load_spectrum
from hubersed.paths import PATHS
from hubersed.plotting.corners import corner_figure, drop_edge_ticks, mark_value, ssfr_inset
from hubersed.plotting.spectra import ABSORPTION_LINES, LADDER_COLOURS, add_cutout, ladder_figure
from hubersed.plotting.style import use_apj_style

TID = 39633332836764152
RES = PATHS["RESULTS"] / "2026-11-01_poco_repeats"
OUT = RES / str(TID)
LABELS = {
    1: "1 MILES",
    2: "2 C3K ER + R matrix",
    3: "3 C3K ER + R matrix + afe",
    4: "4 as 3, recoadd",
}
COLOURS = [LADDER_COLOURS[i] for i in (0, 2, 3, 4)]  # each role has its case 1 colour
NAMES = {
    "logmass_surv": r"$\log M_\star/M_\odot$",
    "logz_zsun": r"$\log Z_\star/Z_\odot$",
    "sigma_smooth": r"$\sigma_\star$ [km s$^{-1}$]",
    "t50": r"$t_{50}$ [Gyr]",
    "dust2": r"$\tau_2$",
    "dust_index": r"$n$",
}
use_apj_style()
z = float(load_spectrum(TID).redshift.value)
pred, logz, draws, ssfr = zip(*(load_fit(OUT / f"step{s}") for s in LABELS), strict=True)

# log Z/Zsun of the MIST2 grid at [Fe/H] = logzsol and [alpha/Fe]
mist = np.loadtxt(RES / "mist2_zh.txt", skiprows=1, comments="[")
feh, afe = np.unique(mist[:, 0]), np.unique(mist[:, 1])
grid = np.log10(mist[:, 3]).reshape(feh.size, afe.size)  # sorted by [Fe/H], then [alpha/Fe]
mist_logz = RegularGridInterpolator((feh, afe), grid - grid[feh == 0, afe == 0])
for d in draws:
    alpha = d["afe"] if "afe" in d.colnames else np.zeros(len(d))
    d["logz_zsun"] = mist_logz(np.column_stack([d["logzsol"], alpha]))

# %% model ladder
steps = [
    {k: p[k] for k in ("wave", "flux", "unc", "mask")}
    | {"z": z, "model": p["spec_ml"], "color": colour, "label": label}
    for p, colour, label in zip(pred, COLOURS, LABELS.values(), strict=True)
]
fig, ax = ladder_figure(steps, ABSORPTION_LINES)
add_cutout(ax[0], plt.imread(RES / "cutouts" / f"{TID}.jpg"))
fig.savefig(OUT / "ladder.png", dpi=150, bbox_inches="tight")

# %% tables: log Z and chi2, median [16, 84] of every parameter
rows = ["step | log Z | ML chi2 / n_pix"]
for label, (value, err), p in zip(LABELS.values(), logz, pred, strict=True):
    rows.append(f"{label} | {value:.2f} +- {err:.2f} | {p['chi2_ml']:.1f} / {p['n_pix']}")
(OUT / "ladder_table.txt").write_text("\n".join(rows) + "\n")

rows = ["quantity | " + " | ".join(LABELS.values()) + "  (median [16, 84])"]
for name in dict.fromkeys(n for d in draws for n in d.colnames):
    q = [np.percentile(d[name], (50, 16, 84)) if name in d.colnames else None for d in draws]
    cells = ("-" if x is None else "{:.3f} [{:.3f}, {:.3f}]".format(*x) for x in q)
    rows.append(f"{name} | " + " | ".join(cells))
(OUT / "corner_summary.txt").write_text("\n".join(rows) + "\n")

# %% catalogue mass and dispersion; the h convention of the FastSpecFit mass is unresolved
fsf = fits.getdata(PATHS["DATA"] / "fastspecfit_v4.0/fastspec-iron-sv3-bright.fits", "SPECPHOT")
fsf = fsf[fsf["TARGETID"] == TID][0]
with fits.open(PATHS["DATA"] / "LI26_VAC" / "BGS_catalog.fits", memmap=True) as h:
    li26 = h["FIT_RES"].data[h["ZCAT"].data["TARGETID"] == TID][0]
    li26 = {"logmass_surv": np.log10(np.ravel(li26["M"])[0]), "sigma_smooth": li26["vd"][0]}

# %% corner
plt.rcParams.update({"xtick.labelsize": 12, "ytick.labelsize": 12})
fig, axes = corner_figure(
    draws,
    NAMES,
    COLOURS,
    margins=(0.95, 1.0, 0.9),
    tails={"t50": 0.05},
    include={name: [value] for name, value in li26.items()},
)
drop_edge_ticks(axes)
names = list(NAMES)
for name, value in li26.items():
    mark_value(axes, names.index(name), value, color="k", ls="-.", lw=0.8)

panel = axes[2, 2]  # FastSpecFit sigma_* as a Gaussian, binned as the draws
edges = np.linspace(*panel.get_xlim(), 31)
gauss = norm(fsf["VDISP"], fsf["VDISP_IVAR"] ** -0.5)
panel.stairs(np.diff(gauss.cdf(edges)), edges, color="k", ls="--", lw=0.8)
panel.set_ylim(0, max(panel.get_ylim()[1], 1.05 * np.diff(gauss.cdf(edges)).max()))

ssfr_inset(fig, axes, ((0, 2), (1, 5)), ssfr, COLOURS, pad=(0.8, 0.6))
patches = [Patch(color=c, label=n) for c, n in zip(COLOURS, LABELS.values(), strict=True)]
lines = [Line2D([], [], color="k", ls=ls, lw=0.8, label=n)
         for n, ls in (("FastSpecFit", "--"), ("Li+26", "-."))]  # fmt: skip
handles = [*patches[0::2], lines[0], *patches[1::2], lines[1]]
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2,
           frameon=False, fontsize=12)  # fmt: skip
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"corners_case2.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.02)
