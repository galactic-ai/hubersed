"""Both-pairs outlier list: weighted conformal p of the summed five-seed flow score, BH at q = 0.1.

QUESTION: which DESI galaxies does the sum of the four five-seed mean scores flag at FDR 10% against
mocks weighted to DESI's (z, S/N), and how many listed galaxies are outliers at least?
HYPOTHESIS: about 3,000 names, as for the same design in the scratch study, most in every
leave-one-seed-out list.
INPUTS: latents.npz (fit.py), scores.npz (score.py), weights.npz (weights.py); 12-12 sample.npz.
SEED: 0 (null envelope draws).
COMMAND: ``uv run python experiments/2026-12-13_both_pairs_outlier_list/analysis.py``.
RESULT: 2026-12-13, weighted BH names 3,111 at q = 0.1 (1,777 at 0.05; plain 798); at least 1,994
are outliers (95%); leave-one-seed-out 2,965-3,295, 2,728 in all five; pair union at q/2 2,143.
Assumptions: the classifier weights are close to exact (weighted BH is valid only asymptotically),
and the null is the old MILES training mocks.
FIGURES: pending (step 6).
"""

import numpy as np
from astropy.table import Table
from scipy.stats import false_discovery_control

from hubersed.detect.conformal import conformal_p, null_envelope, weighted_p
from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-12-13_both_pairs_outlier_list"
SETS = ("cont15", "15", "cont10", "10")
SEEDS = (0, 1, 2, 3, 4)
Q = 0.1
sc, lat, wt = (np.load(OUT / f) for f in ("scores.npz", "latents.npz", "weights.npz"))
keep = np.isin(sc["desi_tid"], wt["desi_tid"])  # the 111,406 of the 12-12 quality cuts
assert np.array_equal(sc["desi_tid"][keep], wt["desi_tid"])
assert np.array_equal(sc["desi_tid"], lat["desi_tid"])
cal = sc["mock_part"] == 2
wc, wd = wt["mock_w"][cal], wt["desi_w"]


def pvalues(sets=SETS, seeds=SEEDS):
    """Return the plain and weighted p of DESI for the sum over sets of the seed-mean score."""
    seeds = list(seeds)
    S = {k: sum(sc[f"{k}_{name}"][seeds].mean(0) for name in sets) for k in ("mock", "desi")}
    return conformal_p(S["mock"][cal], S["desi"][keep]), weighted_p(
        S["mock"][cal], wc, S["desi"][keep], wd
    )


# %% Primary list: weighted BH at q = 0.1, with a q = 0.05 tier; plain BH for comparison.
u, uw = pvalues()
named = false_discovery_control(uw, method="bh") <= Q
tier = false_discovery_control(uw, method="bh") <= Q / 2
plain = false_discovery_control(u, method="bh") <= Q
print(f"weighted BH: {named.sum()} at q = {Q}, {tier.sum()} at q = {Q / 2}; plain: {plain.sum()}")

# %% Inside-list bound at 95%, from the plain p. The envelope bounds the null count of {u <= t} for
# every t at once (V(t) <= m G(t)), so the list holds at least max_t (|named, u <= t| - m G(t))
# galaxies that are outliers against the marginal mocks, whatever the weights.
n, m = int(cal.sum()), len(u)
G = null_envelope(n, m, 0.05)
R = np.cumsum(np.bincount(np.rint(u[named] * (n + 1)).astype(int), minlength=n + 2))[1 : n + 1]
print(f"at least {max(0, (R - m * G).max()):.0f} of the {named.sum()} are outliers (95%)")

# %% Union check: each pair's own summed score at q / 2, and the union of the two lists.
pair = [false_discovery_control(pvalues(s)[1], method="bh") <= Q / 2 for s in (SETS[:2], SETS[2:])]
union = pair[0] | pair[1]
print(
    f"pairs at q = {Q / 2}: cont15 {pair[0].sum()}, cont10 {pair[1].sum()}; union {union.sum()}, "
    f"of which {(union & named).sum()} named"
)

# %% Leave-one-seed-out lists: the primary list with each seed left out of every set's mean.
loo = np.array(
    [
        false_discovery_control(pvalues(seeds=[s for s in SEEDS if s != k])[1], method="bh") <= Q
        for k in SEEDS
    ]
)
print(
    f"leave-one-seed-out sizes {loo.sum(1).tolist()}; {loo.all(0).sum()} in all five, "
    f"{(named & loo.all(0)).sum()} of them named"
)

# %% Named list.
z, snr = lat["desi_cov"][keep].T
t = Table(
    [wt["desi_tid"], z, snr, wd, u, uw, tier, loo.sum(0)],
    names=["TARGETID", "z", "snr_med", "w", "u", "uw", "tier_q05", "n_loo"],
)
t[named].write(OUT / "outliers_q10.csv", overwrite=True)
