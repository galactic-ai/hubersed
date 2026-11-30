"""Evidence and fit quality of the four paper steps of the case-2 ladder, from their pocoMC states.

Steps 1 (MILES), 2 (C3K ER + R matrix, afe 0), 3 (as 2 with free afe) and 4 (as 3, recoadd) of
39633332836764152. For each step: log Z and its error from the pocoMC state, ESS, the largest log
likelihood of the posterior samples, and chi2 of the max-likelihood spectrum (predict.py or fit_ladder
predict) on the fitted pixels. Steps 2 and 3 share data and pixels, so only their log Z and chi2 are
compared; steps 1 and 4 differ in pixels or data.
COMMAND: ``uv run --no-sync python experiments/2026-11-01_poco_repeats/ladder_evidence.py``.
OUTPUT: results/2026-11-01_poco_repeats/39633332836764152/ladder_evidence.txt.
"""

# %%
import importlib.util
from pathlib import Path

import dill
import numpy as np
import pocomc as pc

from hubersed.paths import PATHS

TID = 39633332836764152
HERE = Path(__file__).resolve().parent
OUT = PATHS["RESULTS"] / HERE.name / str(TID)
STEPS = {  # paper step: folder of the pocoMC run, max-likelihood spectrum
    "1 MILES": (OUT / "miles", OUT / "miles" / f"{TID}_miles_maxl.npz"),
    "2 C3K ER + R matrix": (OUT / "afe0", OUT / "afe0" / f"{TID}_afe0_maxl.npz"),
    "3 C3K ER + R matrix + afe": (OUT, OUT / f"{TID}_poco_maxl.npz"),
    "4 as 3, recoadd": (OUT / "recoadd", OUT / "recoadd" / f"{TID}_recoadd_maxl.npz"),
}


def evidence(folder):
    """Return log Z, its error, the ESS and the largest log likelihood of a pocoMC run."""
    s = pc.Sampler.__new__(pc.Sampler)
    with open(folder / "poco_neff1024" / "pmc_final.state", "rb") as f:
        s.__dict__.update(dill.load(f))
    _, w, logl, _ = s.posterior()
    w = w / w.sum()
    logz, logz_err = s.evidence()
    return float(logz), float(logz_err), float(1.0 / np.sum(w**2)), float(np.max(logl))


def chi2(path):
    """Return chi2 and the number of fitted pixels of a max-likelihood spectrum."""
    m = np.load(path)
    good = np.asarray(m["good"], bool)
    r = (m["flux"][good] - m["sp_best"][good]) / m["unc"][good]
    return float(np.sum(r**2)), int(good.sum())


# %% register fit.py's module, whose likelihood the pocoMC states pickle by name
spec = importlib.util.spec_from_file_location("quiescent_fit", HERE / "fit.py")
wrapper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wrapper)
wrapper.load_poco(TID)

# %% one row per step, then the step 3 - step 2 differences
rows, res = [], {}
for label, (folder, maxl) in STEPS.items():
    lz, lz_err, ess, lmax = evidence(folder)
    c2, n = chi2(maxl)
    res[label] = (lz, lz_err, c2)
    rows.append(f"{label:28s} log Z {lz:11.3f} +- {lz_err:.3f}  ESS {ess:6.0f}  max lnlike "
                f"{lmax:11.3f}  chi2 {c2:8.1f} on {n} px ({c2 / n:.3f})")  # fmt: skip
(z2, e2, c2), (z3, e3, c3) = res["2 C3K ER + R matrix"], res["3 C3K ER + R matrix + afe"]
dz, dz_err = z3 - z2, float(np.hypot(e2, e3))
rows.append(f"step 3 - step 2: Delta log Z {dz:+.2f} +- {dz_err:.2f} (Bayes factor "
            f"{np.exp(dz):.0f}), Delta chi2 {c3 - c2:+.1f} on the same pixels")  # fmt: skip
text = "\n".join(rows) + "\n"
(OUT / "ladder_evidence.txt").write_text(text)
print(text + f"wrote {OUT / 'ladder_evidence.txt'}")
