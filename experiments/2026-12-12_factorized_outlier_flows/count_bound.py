"""How many DESI galaxies, at least, does the baseline mock prior not cover?

QUESTION: a lower bound on the number of true outliers among {u <= t}, valid for all t at once, from
the conformal p-values of analysis.py (Song, Jin and Candes 2026, arXiv:2605.20726).
INPUTS: results/2026-12-12_factorized_outlier_flows/pvalues.npz (analysis.py).
SEED: 0 (envelope draws), 1 (coverage check).
COMMAND: ``uv run python experiments/2026-12-12_factorized_outlier_flows/count_bound.py``.
RESULT: 2026-12-13, quality_cuts.py with the AGN cut; null coverage 0.951 (0.899) at 1 - delta = 0.95 (0.9). At
95%, at least 1,861 of 111,406 DESI are outliers (90%: 1,895): 630 among u <= 1e-3, 29 of the 43 at
the floor. Storey fails: 63.0% of DESI have u > 0.5, so the bulk is more typical than the mocks.
"""

import numpy as np

from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-12-12_factorized_outlier_flows"
pv = np.load(OUT / "pvalues.npz")
n, m = int(pv["n_cal"]), len(pv["u"])
t = np.arange(1, n + 1) / (n + 1)  # the p-values a test point can take below 1

# %% Null envelope. Under the null the calibration and test scores are exchangeable, so the test
# points fall in the n + 1 calibration gaps with Dirichlet(1, ..., 1) gap probabilities (Song et al.).
# T is the truncated higher criticism max over ell <= t <= 0.99 of (F(t) - t) / sqrt(t (1 - t)), and
# T_hat its (1 - delta) quantile over B = 10,000 draws plus one point at infinity. Then
# G(t) = t + T_hat sqrt(t (1 - t)) bounds the null ecdf F at every t with probability 1 - delta.
ELL = {"floor": 1 / (n + 1), "1e-3": 1e-3}
B = 10000
rng = np.random.default_rng(0)
T = {k: np.empty(B) for k in ELL}
K = (n + 1) // 2  # lambda = K / (n + 1) = 0.5 for the Storey estimate below
A0 = np.empty(B)  # null count of u > lambda
for b in range(B):
    e = rng.standard_exponential(n + 1)
    c = np.cumsum(rng.multinomial(m, e / e.sum()))[:n]
    A0[b] = m - c[K - 1]
    z = (c / m - t) / np.sqrt(t * (1 - t))
    for k, ell in ELL.items():
        T[k][b] = z[(t >= ell) & (t <= 0.99)].max()
G = {}
for k, ell in ELL.items():
    s = np.maximum(t, ell)
    for d in (0.05, 0.1):
        t_hat = np.sort(T[k])[int(np.ceil((1 - d) * (B + 1))) - 1]
        G[k, d] = np.where(t > 0.99, 1, np.minimum(s + t_hat * np.sqrt(s * (1 - s)), 1))

# Coverage check on 2,000 draws made the literal way: uniform scores, then our p-value rule.
rng = np.random.default_rng(1)
hit = {key: 0 for key in G}
for _ in range(2000):
    j = 1 + n - np.searchsorted(np.sort(rng.random(n)), rng.random(m), side="left")
    F = np.cumsum(np.bincount(j, minlength=n + 2))[1 : n + 1] / m
    for key in G:
        hit[key] += np.all(F <= G[key])
i = np.searchsorted(t, [1 / (n + 1), 1e-3, 1e-2, 0.05])
for (k, d), g in G.items():
    slack = ", ".join(f"{x:.0f}" for x in m * (g[i] - t[i]))
    print(
        f"ell {k}, delta {d}: coverage {hit[k, d] / 2000:.3f}; m (G - t) at t = 1/(n+1), 1e-3, 1e-2, 0.05: {slack}"
    )

# %% Bound, with ell = 1/(n+1) picked from the null table above (no DESI input): the floor keeps the
# envelope tight below 1e-3 for about 10% more width above it. Our u is the randomised p of Song et
# al. rounded up to the grid k / (n + 1), so on the grid both give the same counts, and true outliers
# among {u <= t} are at least R(t) - m G(t) for all t at once. The running maximum is their
# self-refinement.
R = np.cumsum(np.bincount(np.rint(pv["u"] * (n + 1)).astype(int), minlength=n + 2))[1 : n + 1]
for d in (0.05, 0.1):
    low = np.maximum.accumulate(np.maximum(R - m * G["floor", d], 0))
    at = ", ".join(f"{x:.0f}" for x in low[i])
    print(
        f"1 - delta = {1 - d}: at least {low[-1]:.0f} outliers; at t = 1/(n+1), 1e-3, 1e-2, 0.05: {at}"
    )

# %% Point estimate (Storey, as in Bates et al.): pi0 = (1 + #{u > lambda}) / (m (1 - lambda)) at
# lambda = 0.5, and m (1 - pi0) outliers. The 16-84% range is the null scatter of #{u > lambda},
# calibration luck included, from the draws above, taking the inlier count to be about m. It needs
# the inlier u to be uniform above lambda; the share of DESI above 0.5 tests that.
est = m - (1 + m - R[K - 1]) / (1 - K / (n + 1))
lo, hi = est + np.percentile(A0 - m * (1 - K / (n + 1)), [16, 84]) / (1 - K / (n + 1))
print(
    f"Storey, lambda = 0.5: {est:.0f} outliers (16-84%: {lo:.0f} to {hi:.0f}); "
    f"{1 - R[K - 1] / m:.3f} of DESI have u > 0.5"
)
