"""Step 4. Covariate-shift weights w(z, S/N) = p_DESI / p_mock for the weighted conformal p-values.

A gradient boosting classifier of DESI (the quality-cut sample) against all S/N > 3 mocks on
(z, log10 S/N), cross-fitted over five folds so no row's weight comes from a model that saw it.
The weight is the odds ratio times n_mock / n_DESI (Tibshirani et al. 2019, arXiv:1904.06019),
normalised to mean 1 over the calibration mocks. Writes weights.npz.
COMMAND: ``uv run python experiments/2026-12-13_both_pairs_outlier_list/weights.py``.
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-12-13_both_pairs_outlier_list"
lat = np.load(OUT / "latents.npz")
sample = np.load(PATHS["RESULTS"] / "2026-12-12_factorized_outlier_flows" / "sample.npz")
keep = np.isin(lat["desi_tid"], sample["target_id"])
xm = np.c_[lat["mock_cov"][:, 0], np.log10(lat["mock_cov"][:, 1])]
xd = np.c_[lat["desi_cov"][keep, 0], np.log10(lat["desi_cov"][keep, 1])]
x, y = np.r_[xm, xd], np.r_[np.zeros(len(xm)), np.ones(len(xd))]
p = np.empty(len(x))
for fit, held in StratifiedKFold(5, shuffle=True, random_state=0).split(x, y):
    clf = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, min_samples_leaf=200, random_state=0
    )
    p[held] = clf.fit(x[fit], y[fit]).predict_proba(x[held])[:, 1]
p = np.clip(p, 1e-6, 1 - 1e-6)
w = p / (1 - p) * len(xm) / len(xd)
cal = lat["mock_part"] == 2
w /= w[: len(xm)][cal].mean()
wm, wd = w[: len(xm)], w[len(xm) :]
# balance: largest gap between weighted calibration mocks and DESI over a z x S/N grid
edges = [[0, 0.05, 0.1, 0.2, 0.3, 0.45, 0.61], np.log10([3, 4, 5, 7, 10, 20, 50, 1e4])]
hm = np.histogram2d(*xm[cal].T, edges, weights=wm[cal])[0] / wm[cal].sum()
hd = np.histogram2d(*xd.T, edges)[0] / len(xd)
n_eff = wm[cal].sum() ** 2 / (wm[cal] ** 2).sum()
print(
    f"calibration n_eff {n_eff:.0f} of {cal.sum()}, max w {wm[cal].max():.1f}; "
    f"largest z x S/N share gap {np.abs(hm - hd).max():.4f}"
)
np.savez(OUT / "weights.npz", mock_w=wm, desi_w=wd, desi_tid=lat["desi_tid"][keep])
