"""Both-pairs outlier list: conformal p of the summed five-seed flow score, BH at q = 0.1.

QUESTION: which DESI galaxies does the sum of the four five-seed mean scores flag at FDR 10% against
the DESI-z calibration mocks?
HYPOTHESIS: about 3,000 names, as with the old mocks (3,111 at 5e597c6).
INPUTS: latents.npz (fit.py), scores.npz (score.py), weights.npz of 2026-12-13_desi_matched_mocks.
SEED: none.
COMMAND: ``uv run python experiments/2026-12-13_both_pairs_outlier_list/analysis.py``.
RESULT: 2026-12-13, BH names 3,899 at q = 0.1 (2,161 at 0.05), all in the weighted list (4,327).
Old mocks (5e597c6): 3,111, of which 3,031 are named again.
Assumptions: the calibration mocks stand for DESI's inliers (their S/N runs higher); cont15 flows
were best at epochs 1191-1199.
FIGURES: pending (step 6).
"""

import numpy as np
from astropy.table import Table
from scipy.stats import false_discovery_control

from hubersed.detect.conformal import conformal_p, weighted_p
from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-12-13_both_pairs_outlier_list"
SETS = ("cont15", "15", "cont10", "10")
Q = 0.1
sc, lat = (np.load(OUT / f) for f in ("scores.npz", "latents.npz"))
wt = np.load(PATHS["RESULTS"] / "2026-12-13_desi_matched_mocks" / "weights.npz")
keep = np.isin(sc["desi_tid"], wt["desi_tid"])  # the 111,406 of the 12-12 quality cuts
assert np.array_equal(sc["desi_tid"][keep], wt["desi_tid"])
assert np.array_equal(sc["desi_tid"], lat["desi_tid"])
cal = sc["mock_part"] == 2
o = np.argsort(wt["cal_tid"])
assert np.array_equal(wt["cal_tid"][o], sc["mock_tid"][cal])
wc, wd = wt["cal_w"][o], wt["desi_w"]


# %% Primary list: plain BH at q = 0.1, with a q = 0.05 tier; BH on p weighted to DESI's (z, S/N)
# as a check.
S = {k: sum(sc[f"{k}_{name}"].mean(0) for name in SETS) for k in ("mock", "desi")}
u = conformal_p(S["mock"][cal], S["desi"][keep])
uw = weighted_p(S["mock"][cal], wc, S["desi"][keep], wd)
named = false_discovery_control(u, method="bh") <= Q
tier = false_discovery_control(u, method="bh") <= Q / 2
weighted = false_discovery_control(uw, method="bh") <= Q
print(
    f"BH: {named.sum()} at q = {Q}, {tier.sum()} at q = {Q / 2}; weighted {weighted.sum()}, "
    f"{(named & ~weighted).sum()} named but not in the weighted list"
)

# %% Named list.
z, snr = lat["desi_cov"][keep].T
t = Table(
    [wt["desi_tid"], z, snr, wd, u, uw, tier],
    names=["TARGETID", "z", "snr_med", "w", "u", "uw", "tier_q05"],
)
t[named].write(OUT / "outliers_q10.csv", overwrite=True)
