"""Does a post-starburst SFH describe 39633421919584782 better than the stochastic SFH?

QUESTION: how do the two SFH models of fit.py compare in chi2, log Z and SFH posterior?
HYPOTHESIS: none fixed. If both fit well, the SFH prior does not limit the fit.
INPUTS: <model>/{fit.h5,predict.npz,pmc_final.state} of fit.py and the DR10 cutout.
SEED: none here (posterior draws in fit.py predict, seed 0).
COMMAND: ``SPS_HOME=<fsps> uv run --no-sync python experiments/2026-11-14_poco_psb_sfh/analysis.py``.
RESULT: both fit equally well, ML chi2 5642.6 (stochastic) and 5643.2 (psb) on 5482 pixels. Surviving
log M* is 7.15 and 7.14, and 44% and 46% of the mass formed in the last 1.5 Gyr. log Z is
102443.1 +- 1.6 and 102439.5 +- 0.4.
Assumptions: no broad lines; the psb prior rejects draws with an age bin below 1 Myr, which lowers
its log Z by about 0.35. The log Z errors cover only the last importance sampling of pocoMC, not the
scatter between runs.
FIGURES: fit.png, sfh.png, corner.png and the table summary.txt.
"""

# %%
import dill
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
from fit import MODELS, OUT, TID, make_model
from matplotlib.patches import Patch
from prospect.io.read_results import results_from

from hubersed.io.desi import load_spectrum
from hubersed.plotting.corners import corner_figure, drop_edge_ticks
from hubersed.plotting.sfh import LOOKBACK_LABEL
from hubersed.plotting.spectra import EMISSION_LINES, LADDER_COLOURS, add_cutout, ladder_figure
from hubersed.plotting.style import use_apj_style

LABELS = {"stochastic": "Stochastic SFH", "psb": "Post-starburst SFH"}
COLOURS = dict(zip(MODELS, LADDER_COLOURS[3:], strict=True))
NAMES = {
    "logmass_surv": r"$\log M_\star/M_\odot$",
    "logzsol": r"[Fe/H]",
    "afe": r"[$\alpha$/Fe]",
    "dust2": r"$\tau_2$",
    "dust_index": r"$n$",
    "gas_logz": r"$\log Z_{\rm gas}/Z_\odot$",
    "f_1.5Gyr": r"$f_{<1.5\,{\rm Gyr}}$",
}
AGE = np.geomspace(1e-3, 12.8, 400)  # Gyr, since the psb bins move from draw to draw
use_apj_style()
z = float(load_spectrum(TID).redshift.value)


def load(name):
    """Return predict.npz, log Z with its error, the draws and their sSFR in 1/yr on AGE."""
    folder = OUT / name
    pred = dict(np.load(folder / "predict.npz", allow_pickle=True))
    state = dill.loads((folder / "pmc_final.state").read_bytes())
    chain = results_from(str(folder / "fit.h5"))[0]["unstructured_chain"][pred["draws"]]

    model = make_model(name, z, 10.0)  # the floor does not enter the SFH
    draws = Table(chain, names=pred["labels"].tolist())
    draws["logmass_surv"] = draws["logmass"] + np.log10(pred["mfrac"])
    ssfr, times = [], []

    for theta, surviving in zip(chain, 10 ** draws["logmass_surv"], strict=True):
        model.set_parameters(theta)
        mass, bins = model.params["mass"], 10 ** model.params["agebins"] / 1e9
        edges, formed = np.append(bins[:, 0], bins[-1, 1]), np.append(0, mass.cumsum()) / mass.sum()
        sfr = mass / np.diff(edges) / 1e9
        ssfr.append(sfr[np.searchsorted(edges[1:], AGE)] / surviving)
        times.append((np.interp(1.5, edges, formed), np.interp(0.5, formed, edges)))

    draws["f_1.5Gyr"], draws["t50"] = np.transpose(times)
    return pred, (float(state["logz"]), float(state["logz_err"])), draws, np.array(ssfr)


pred, logz, draws, ssfr = (
    dict(zip(MODELS, x, strict=True)) for x in zip(*map(load, MODELS), strict=True)
)

# %% best fits
steps = [
    {k: pred[m][k] for k in ("wave", "flux", "unc", "mask")}
    | {"z": z, "model": pred[m]["spec_ml"], "color": COLOURS[m], "label": LABELS[m]}
    for m in MODELS
]
fig, ax = ladder_figure(steps, EMISSION_LINES)
add_cutout(ax[0], plt.imread(OUT.parent / "cutouts" / f"{TID}.jpg"))
fig.savefig(OUT / "fit.png", dpi=150, bbox_inches="tight")

# %% star formation histories, median and 16-84%
fig, ax = plt.subplots(figsize=(6, 4))
for m in MODELS:
    lo, mid, hi = np.percentile(ssfr[m], (16, 50, 84), axis=0)
    ax.fill_between(AGE, lo, hi, color=COLOURS[m], alpha=0.25, lw=0)
    ax.plot(AGE, mid, color=COLOURS[m], label=LABELS[m])
ax.set(xscale="log", yscale="log", xlabel=LOOKBACK_LABEL, ylabel=r"sSFR [yr$^{-1}$]")
ax.legend(frameon=False)
fig.savefig(OUT / "sfh.png", dpi=150, bbox_inches="tight")

# %% corner
fig, axes = corner_figure(
    [draws[m] for m in MODELS], NAMES, list(COLOURS.values()), margins=(0.95, 1.0, 0.1)
)
drop_edge_ticks(axes)
fig.legend(handles=[Patch(color=COLOURS[m], label=LABELS[m]) for m in MODELS], frameon=False)
fig.savefig(OUT / "corner.png", dpi=150, bbox_inches="tight")

# %% table: log Z, chi2 and median [16, 84] of every parameter
rows = ["quantity | " + " | ".join(LABELS.values()) + "  (median [16, 84])"]
rows.append("log Z | " + " | ".join("{:.2f} +- {:.2f}".format(*logz[m]) for m in MODELS))
rows.append("ML chi2 / n_pix | " + " | ".join(f"{pred[m]['chi2_ml']:.1f} / {pred[m]['n_pix']}"
                                              for m in MODELS))  # fmt: skip
for name in dict.fromkeys(n for m in MODELS for n in draws[m].colnames):
    q = [np.percentile(draws[m][name], (50, 16, 84)) if name in draws[m].colnames else None
         for m in MODELS]  # fmt: skip
    cells = ("-" if x is None else "{:.3f} [{:.3f}, {:.3f}]".format(*x) for x in q)
    rows.append(f"{name} | " + " | ".join(cells))
(OUT / "summary.txt").write_text("\n".join(rows) + "\n")
