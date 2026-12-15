"""UberSED outlier list: conformal p of the summed five-seed flow score, BH at q = 0.1.

QUESTION: how many DESI galaxies does the UberSED pipeline (improved prior, C3K ER, bank R, masked
lines) flag at FDR 10%, against 3,899 for the baseline (2026-12-13_both_pairs_outlier_list)?
HYPOTHESIS: fewer outliers than the baseline's 3,899.
INPUTS: latents.npz and scores.npz of flows.sh; sample.npz of 2026-12-12_factorized_outlier_flows.
SEED: none.
COMMAND: ``uv run python experiments/2026-12-14_ubersed_mocks/analysis.py``.
RESULT: pending.
Assumptions: the calibration mocks stand for DESI's inliers; no (z, S/N) weighting.
FIGURES: none yet.
"""

import numpy as np
from astropy.table import Table
from scipy.stats import false_discovery_control

from hubersed.detect.conformal import conformal_p
from hubersed.detect.outlier_flows import SETS
from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-12-14_ubersed_mocks"
Q = 0.1
sc, lat = (np.load(OUT / f) for f in ("scores.npz", "latents.npz"))
sample = np.load(PATHS["RESULTS"] / "2026-12-12_factorized_outlier_flows" / "sample.npz")
keep = np.isin(sc["desi_tid"], sample["target_id"])  # the 111,406 of the 12-12 quality cuts
assert keep.sum() == len(sample["target_id"])
assert np.array_equal(sc["desi_tid"], lat["desi_tid"])
cal = sc["mock_part"] == 2


# %% Plain BH at q = 0.1, with a q = 0.05 tier, and the overlap with the baseline list.
S = {k: sum(sc[f"{k}_{name}"].mean(0) for name in SETS) for k in ("mock", "desi")}
u = conformal_p(S["mock"][cal], S["desi"][keep])
adj = false_discovery_control(u, method="bh")
named, tier = adj <= Q, adj <= Q / 2
base = Table.read(PATHS["RESULTS"] / "2026-12-13_both_pairs_outlier_list" / "outliers_q10.csv")
both = np.isin(sc["desi_tid"][keep][named], base["TARGETID"]).sum()
print(f"BH: {named.sum()} at q = {Q}, {tier.sum()} at q = {Q / 2}; {both} in the baseline list")

# %% Named list.
z, snr = lat["desi_cov"][keep].T
t = Table(
    [sc["desi_tid"][keep], z, snr, u, tier], names=["TARGETID", "z", "snr_med", "u", "tier_q05"]
)
t[named].write(OUT / "outliers_q10.csv", overwrite=True)
