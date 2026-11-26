"""Mean residual of each ladder fit of 256 in the Lick Mg b, Fe5270 and Fe5335 bands.

QUESTION: do the scaled-solar fits of 256 (39633332836764152; MILES, C3K HR) leave Mg b deeper or Fe
weaker than the data, and do the [alpha/Fe] fits remove it?
HYPOTHESIS: none registered. An alpha-enhanced galaxy fitted with scaled-solar models leaves a negative
residual in Mg b (data deeper than model) and a positive one in Fe (Park+25, at fixed [Fe/H]).
INPUTS: the max-likelihood predictions of results/2026-11-01_poco_repeats/<TID>/ (one per ladder step);
Lick feature bands from FSPS data/allindices.dat (Worthey & Ottaviani 1997), air to vacuum.
SEED: none.
COMMAND: ``uv run --no-sync python experiments/2026-11-25_case2_caveats/lick_residuals.py``.
RESULT: 2026-11-25. No step leaves a measurable Mg b residual: MILES -0.004 +- 0.034, C3K HR
-0.023 +- 0.033, the [alpha/Fe] fits +0.008 to +0.018 (+- 0.034). Fe5335 is -0.05 +- 0.02 in every
step, so it does not depend on the library. The [alpha/Fe] preference of the fits does not come from
the Mg b band alone.
FIGURES: results/2026-11-25_case2_caveats/39633332836764152/lick_residuals.txt.
"""

import os
from pathlib import Path

import numpy as np

from hubersed.paths import PATHS
from hubersed.sps.utils import _airtovac

TID = 39633332836764152
RES = PATHS["RESULTS"] / "2026-11-01_poco_repeats" / str(TID)
OUT = PATHS["RESULTS"] / "2026-11-25_case2_caveats" / str(TID)
STEPS = {
    "MILES": RES / "miles" / f"{TID}_miles_maxl.npz",
    "C3K HR (degraded)": RES / "c3k_hr" / f"{TID}_c3k_hr_maxl.npz",
    "C3K HR + afe (degraded)": RES / "c3k_hr_afe" / f"{TID}_c3k_hr_afe_maxl.npz",
    "C3K ER + afe, median LSF": RES / "median_lsf" / f"{TID}_median_lsf_pred.npz",
    "C3K ER + afe + R matrix, DR1": RES / f"{TID}_poco_maxl.npz",
    "C3K ER + afe + R matrix, recoadd": RES / "recoadd" / f"{TID}_recoadd_maxl.npz",
}
INDICES = ("Mgb", "Fe5270", "Fe5335")


def feature_bands():
    """Return each index's feature band in rest vacuum A, from FSPS allindices.dat."""
    table = np.genfromtxt(Path(os.environ["SPS_HOME"]) / "data" / "allindices.dat", dtype=None,
                          encoding=None, comments="#")  # fmt: skip
    return {str(r[-1]): (float(_airtovac(r[0])), float(_airtovac(r[1]))) for r in table
            if str(r[-1]) in INDICES}  # fmt: skip


def main():
    """Write the mean chi and the mean fractional residual in each band for every step."""
    OUT.mkdir(parents=True, exist_ok=True)
    bands = feature_bands()
    lines = [f"# {TID}: inverse-variance mean of (data - model) / model, and mean chi, in each band",
             "step | " + " | ".join(f"{n} {lo:.1f}-{hi:.1f} A" for n, (lo, hi) in bands.items())]  # fmt: skip
    for name, path in STEPS.items():
        d = np.load(path)
        rest = d["wave"] / (1 + float(d["z"]))
        good = np.asarray(d["good"], bool) & np.isfinite(d["unc"]) & (d["unc"] > 0)
        cells = []
        for lo, hi in bands.values():
            sel = good & (rest > lo) & (rest < hi)
            w = (d["sp_best"][sel] / d["unc"][sel]) ** 2
            frac = (d["flux"][sel] - d["sp_best"][sel]) / d["sp_best"][sel]
            chi = (d["flux"][sel] - d["sp_best"][sel]) / d["unc"][sel]
            err = 1 / np.sqrt(np.sum(w))
            cells.append(f"{np.sum(frac * w) / np.sum(w):+.4f} +- {err:.4f} (chi {chi.mean():+.2f}, "
                         f"n {sel.sum()})")  # fmt: skip
        lines.append(f"{name} | " + " | ".join(cells))
    (OUT / "lick_residuals.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
