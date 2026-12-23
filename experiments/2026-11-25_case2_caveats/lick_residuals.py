"""Mean residual of each ladder fit of 256 in the Lick Mg b, Fe5270 and Fe5335 bands.

QUESTION: do the scaled-solar fits of 256 (39633332836764152; steps 1 and 2) leave Mg b deeper or Fe
weaker than the data, and do the [alpha/Fe] fits remove it?
HYPOTHESIS: none registered. An alpha-enhanced galaxy fitted with scaled-solar models leaves a negative
residual in Mg b (data deeper than model) and a positive one in Fe (Park+25, at fixed [Fe/H]).
INPUTS: step<step>/predict.npz of the four ladder steps in results/2026-11-01_poco_repeats/<TID>/;
Lick feature bands from FSPS data/allindices.dat (Worthey & Ottaviani 1997), air to vacuum.
SEED: none.
COMMAND: ``uv run --no-sync python experiments/2026-11-25_case2_caveats/lick_residuals.py``.
RESULT: 2026-12-21. No step leaves a measurable Mg b residual: steps 1 to 4 give +0.000, -0.012,
+0.026 and +0.018 (+- 0.035 or less). Fe5335 is -0.050 to -0.056 +- 0.020 in every step, so it does not
depend on the library. The [alpha/Fe] preference of the fits does not come from the Mg b band alone.
FIGURES: results/2026-11-25_case2_caveats/39633332836764152/lick_residuals.txt.
"""

import os
from pathlib import Path

import numpy as np

from hubersed.io.desi import load_spectrum
from hubersed.paths import PATHS
from hubersed.sps.utils import _airtovac

TID = 39633332836764152
RES = PATHS["RESULTS"] / "2026-11-01_poco_repeats" / str(TID)
OUT = PATHS["RESULTS"] / "2026-11-25_case2_caveats" / str(TID)
STEPS = {
    1: "1 MILES",
    2: "2 C3K ER + R matrix",
    3: "3 C3K ER + R matrix + afe",
    4: "4 as 3, recoadd",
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
    z = float(load_spectrum(TID).redshift.value)
    lines = [f"# {TID}: inverse-variance mean of (data - model) / model, and mean chi, in each band",
             "step | " + " | ".join(f"{n} {lo:.1f}-{hi:.1f} A" for n, (lo, hi) in bands.items())]  # fmt: skip
    for step, name in STEPS.items():
        d = np.load(RES / f"step{step}" / "predict.npz")
        rest = d["wave"] / (1 + z)
        cells = []
        for lo, hi in bands.values():
            sel = d["mask"] & (rest > lo) & (rest < hi)
            w = (d["spec_ml"][sel] / d["unc"][sel]) ** 2
            frac = (d["flux"][sel] - d["spec_ml"][sel]) / d["spec_ml"][sel]
            chi = (d["flux"][sel] - d["spec_ml"][sel]) / d["unc"][sel]
            err = 1 / np.sqrt(np.sum(w))
            cells.append(f"{np.sum(frac * w) / np.sum(w):+.4f} +- {err:.4f} (chi {chi.mean():+.2f}, "
                         f"n {sel.sum()})")  # fmt: skip
        lines.append(f"{name} | " + " | ".join(cells))
    (OUT / "lick_residuals.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
