"""Line windows of 39627770174637084 with the MILES + Byler MAP, MILES + Cue and UberSED fits.

QUESTION: how far does the MILES + Byler MAP miss each emission line, next to Cue and UberSED?
HYPOTHESIS: none, a look at the fit.
INPUTS: miles_byler export here; miles_cue and ubersed exports of 2026-10-18_issue14_figures.
SEED: none.
COMMAND: ``uv run --no-sync python experiments/2026-12-08_byler_map_39627770174637084/analysis.py``.
RESULT: 2026-12-09, windows.txt. chi2/N Byler, Cue, UberSED: Halpha+[NII] 79.0, 50.2, 1.9;
[OIII]5007 56.9, 42.9, 1.0; [OII]3727 26.4, 5.3, 2.2.
Assumptions: each chi is on the data its model was fit to (UberSED: recoadd); data is the DR1 coadd.
FIGURES: windows.png in results/2026-12-08_byler_map_39627770174637084/.
"""

# %%
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table

from hubersed.conversion import to_flambda
from hubersed.paths import PATHS
from hubersed.plotting.style import use_apj_style

TID = 39627770174637084
RES = PATHS["RESULTS"]
OUT = RES / "2026-12-08_byler_map_39627770174637084"
EXPORTS = {
    "byler": OUT / "export" / f"emission_line_{TID}_miles_byler.npz",
    "cue": RES / "2026-10-18_issue14_figures" / "export" / f"emission_line_{TID}_miles_cue.npz",
    "uber": RES / "2026-10-18_issue14_figures" / "export" / f"emission_line_{TID}_ubersed.npz",
}
RUNS = {  # colours as in the issue 14 windows figure, Byler takes the free orange
    "byler": ("MILES + Byler MAP", "#e08214"),
    "cue": ("MILES + Cue", "#4393c3"),
    "uber": ("UberSED", "#b2182b"),
}
WINDOWS = {  # as experiments/2026-10-15_broadline_free_amplitude/map.py
    "[OII]3727": (3718, 3740),
    "[NeIII]3869": (3860, 3878),
    "[OIII]4363": (4355, 4372),
    "Hbeta": (4850, 4876),
    "[OIII]5007": (4997, 5020),
    "[OI]6300": (6290, 6312),
    "Halpha+[NII]": (6540, 6595),
    "[SII]": (6705, 6745),
    "[OII]7325": (7312, 7340),
}

# %% each fit's wavelengths, data, mask, model and chi, with fluxes in maggies
rows = {}
for run, path in EXPORTS.items():
    d = np.load(path)
    rows[run] = {
        "wave": d["wave_obs"].astype(float),
        "rest": d["wave_rest"].astype(float),
        "flux": 1e-6 * d["flux"].astype(float),
        "mask": d["mask"],
        "model": 1e-6 * d["model"],
        "chi": d["chi"].astype(float),
    }
assert all(np.allclose(r["wave"], rows["byler"]["wave"]) for r in rows.values())

# %% line windows as the issue 14 windows figure draws them, with chi2/N per window
use_apj_style()
p = rows["byler"]
fig, ax = plt.subplots(
    2,
    len(WINDOWS),
    figsize=(3.2 * len(WINDOWS), 6.0),
    gridspec_kw={"height_ratios": [3, 1.3], "hspace": 0.05},
    sharex="col",
)
stat = {f"{run} {q}": [] for run in RUNS for q in ("chi2/N", "N")}
for i, (key, (a, b)) in enumerate(WINDOWS.items()):
    win = (p["rest"] >= a) & (p["rest"] < b)
    data = to_flambda(p["wave"][win] * u.AA, p["flux"][win] * u.mgy).value
    ax[0, i].plot(p["rest"][win], np.where(p["mask"][win], data, np.nan), color="0.2", lw=1.0)
    handles = []
    for run, (_, color) in RUNS.items():
        r = rows[run]
        w = (r["rest"] >= a) & (r["rest"] < b)
        m = w & r["mask"]
        c2n = float(np.sum(r["chi"][m] ** 2) / m.sum())
        stat[f"{run} chi2/N"].append(c2n)
        stat[f"{run} N"].append(m.sum())
        model = to_flambda(r["wave"][w] * u.AA, r["model"][w] * u.mgy).value
        (h,) = ax[0, i].plot(
            r["rest"][w], np.where(r["mask"][w], model, np.nan),
            color=color, lw=1.1, label=rf"$\chi^2/N$ = {c2n:.1f}",
        )  # fmt: skip
        handles.append(h)
        ax[1, i].plot(r["rest"][w], r["chi"][w], color=color, lw=0.9)
    ax[0, i].set_title(key, fontsize=14)
    lo, hi = ax[0, i].get_ylim()
    ax[0, i].set_ylim(lo, lo + 1.45 * (hi - lo))  # room for the chi2 legend above the lines
    ax[0, i].legend(handles=handles, frameon=False, fontsize=10, loc="upper left")
    for h in (-2, 2):
        ax[1, i].axhline(h, color="0.3", ls=":", lw=0.8)
    ax[1, i].axhline(0, color="0.3", lw=0.6)
    ax[1, i].set_ylim(-5, 5)
    ax[1, i].set_xlabel(r"rest [$\AA$]", fontsize=12)
ax[0, 0].set_ylabel(r"$f_\lambda$ [$10^{-17}$ cgs $\AA^{-1}$]", fontsize=13)
ax[1, 0].set_ylabel(r"$\chi$", fontsize=13)
handles = [plt.Line2D([], [], color="0.2", lw=2)] + [
    plt.Line2D([], [], color=c, lw=3) for _, c in RUNS.values()
]
names = ["DESI DR1 coadd (UberSED was fit to the recoadd)"] + [n for n, _ in RUNS.values()]
fig.legend(handles, names, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=4, fontsize=13,
           frameon=False)  # fmt: skip
fig.savefig(OUT / "windows.png", dpi=130, bbox_inches="tight")

table = Table({"window": list(WINDOWS)} | stat)
for run in RUNS:
    table[f"{run} chi2/N"].format = ".1f"
table.write(OUT / "windows.txt", format="ascii.fixed_width_two_line", overwrite=True)
