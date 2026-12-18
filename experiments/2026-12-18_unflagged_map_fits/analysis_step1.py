"""Does the MAP with fixed SFH hyperparameters reach the pocoMC best fit, and does it converge?

QUESTION: does the MAP of fit.py match the pocoMC best fit of 39633332836764152 within 0.02 in chi2/N?
HYPOTHESIS: yes, and the five 2026-12-17 targets converge and fit better than with free hyperparameters.
INPUTS: results/2026-12-18_unflagged_map_fits/step1/ (fit.py), results/2026-12-17_ubersed_map_residuals/,
results/2026-11-01_poco_repeats/39633332836764152/39633332836764152_poco_maxl.npz,
results/2026-12-17_outlier_cutouts/cutouts/.
SEED: start k of a target is seeded [TARGETID, k] in fit.py.
COMMAND: uv run python experiments/2026-12-18_unflagged_map_fits/analysis_step1.py
RESULT: not run yet.
FIGURES: ladder_<TARGETID>.png, data, best model and chi, blank where nothing was fitted.
"""

# %% Best start of each target over both hyperparameter sets
import matplotlib.pyplot as plt
import numpy as np

from hubersed.paths import PATHS
from hubersed.plotting.spectra import (
    ABSORPTION_LINES,
    EMISSION_LINES,
    LADDER_COLOURS,
    add_cutout,
    ladder_figure,
)

R = PATHS["RESULTS"]
OUT = R / "2026-12-18_unflagged_map_fits" / "step1"
CUTOUTS = R / "2026-12-17_outlier_cutouts" / "cutouts"


def chi2n(flux, pred, unc, mask):
    """Return chi2 per pixel over ``mask``."""
    return float(np.mean(((flux - pred) / unc)[mask] ** 2))


best = {}
for tid in np.load(OUT / "inputs.npz")["target_id"]:
    for hypers in ("quiescent", "emission"):
        runs = [dict(np.load(f)) for f in OUT.glob(f"fit_{tid}_{hypers}_*.npz")]
        if not runs:
            continue
        r = min(runs, key=lambda r: r["fun"][1])
        r["c2"] = chi2n(r["flux"], r["pred"], r["unc"], r["mask"])
        line, n = r["line_pix"], r["mask"].sum()
        lines = chi2n(r["flux"], r["pred"], r["unc"], line) if line.any() else np.nan
        cont = chi2n(r["flux"], r["pred"], r["unc"], r["mask"] & ~line)
        print(f"{tid} {hypers}: {sum(x['success'][1] for x in runs)} of {len(runs)} starts converged, "
              f"chi2/N {r['c2']:.3f} (lines {lines:.2f}, continuum {cont:.2f}), restart gain "
              f"{2 * (r['fun'][0] - r['fun'][1]) / n:.4f}, evaluations {min(x['nfev'][0] for x in runs)}-"
              f"{max(x['nfev'][0] for x in runs)}")  # fmt: skip
        if tid not in best or r["c2"] < best[tid]["c2"]:
            best[tid] = r

# %% Against pocoMC, and against the 12-17 MAPs with free hyperparameters
for tid, r in best.items():
    poco = R / "2026-11-01_poco_repeats" / str(tid) / f"{tid}_poco_maxl.npz"
    if poco.exists():
        old, name = np.load(poco), "pocoMC"
        c2 = chi2n(old["flux"], old["sp_best"], old["unc"], old["good"])
    else:
        files = (R / "2026-12-17_ubersed_map_residuals").glob(f"fit_{tid}_*.npz")
        old, name = min((np.load(f) for f in files), key=lambda d: float(d["fun"])), "12-17 MAP"
        c2 = chi2n(old["flux"], old["pred"], old["unc"], old["mask"])
    print(f"{tid}: chi2/N {r['c2']:.3f}, {name} {c2:.3f}, difference {r['c2'] - c2:+.3f}")

# %% Best model of each target as a one-step ladder, with the colour of its line-model step
QUIESCENT = (39627770317246630, 39633332836764152)
for tid, r in best.items():
    step = {k: r[k] for k in ("wave", "flux", "unc", "mask")}
    step |= {"model": r["pred"], "z": float(r["z"][0]), "color": LADDER_COLOURS[3]}
    lines, bottom = (ABSORPTION_LINES, 0.04) if tid in QUIESCENT else (EMISSION_LINES, 0.58)
    fig, ax = ladder_figure([step], lines)
    ax[0].set_ylim(0, np.nanpercentile(ax[0].lines[0].get_ydata(), 99.5))  # strong lines run off
    add_cutout(ax[0], plt.imread(CUTOUTS / f"{tid}.jpg"), rect=(0.885, bottom, 0.11, 0.34))
    fig.savefig(OUT / f"ladder_{tid}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
