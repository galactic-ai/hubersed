"""Evidence and fit quality of the four paper steps of the case-2 ladder, from their pocoMC states.

Steps 1 (MILES), 2 (C3K ER + R matrix, afe 0), 3 (as 2 with free afe) and 4 (as 3, recoadd) of
39633332836764152. For each step: log Z and its error from the pocoMC state, ESS, the largest log
likelihood of the posterior samples, and chi2 of the max-likelihood spectrum (predict.py) on the fitted
pixels. Steps 2 and 3 share data and pixels, so only their log Z and chi2 are compared; steps 1 and 4
differ in pixels or data.
COMMAND: ``uv run --no-sync python experiments/2026-11-01_poco_repeats/ladder_evidence.py``.
OUTPUT: results/2026-11-01_poco_repeats/39633332836764152/ladder_evidence.txt.
"""

# %%
import fit
import numpy as np

TID = 39633332836764152
OUT = fit.OUT / str(TID)
STEPS = {  # paper step: step of fit.py, max-likelihood spectrum
    "1 MILES": ("miles", OUT / "miles" / f"{TID}_miles_maxl.npz"),
    "2 C3K ER + R matrix": ("afe0", OUT / "afe0" / f"{TID}_afe0_maxl.npz"),
    "3 C3K ER + R matrix + afe": ("dr1", OUT / f"{TID}_poco_maxl.npz"),
    "4 as 3, recoadd": ("recoadd", OUT / "recoadd" / f"{TID}_recoadd_maxl.npz"),
}


def evidence(step):
    """Return log Z, its error, the ESS and the largest log likelihood of a pocoMC run."""
    s = fit.load_run(TID, step)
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


# %% one row per step, then the step 3 - step 2 differences
rows, res = [], {}
for label, (step, maxl) in STEPS.items():
    lz, lz_err, ess, lmax = evidence(step)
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
