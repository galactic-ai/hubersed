"""Which DESI galaxies does the baseline mock prior not reproduce, and is it the continuum or the lines?

QUESTION: at FDR 5% (BH on conformal p-values of -log p(s_cont15) p(s_15 | s_cont15)), which DESI
galaxies are outliers, and does the continuum or the lines-given-continuum part flag them?
HYPOTHESIS: flags concentrate in the lines-given-continuum part (fixed N/O, no DIG, no AGN in mocks).
INPUTS: results/2026-12-12_factorized_outlier_flows/flows.pt and latents.npz (fit.py, on
mocks_cue_sigma_v2), sample.npz (scripts/quality_cuts.py, the DESI cuts).
SEED: 0 (fit.py; flow samples in analysis.py).
COMMAND: ``uv run python experiments/2026-12-12_factorized_outlier_flows/analysis.py``.
RESULT: 2026-12-12; q_c trained on the Mac cpu, q_fc on an A100 (one-cycle, 800 epochs each). Stop-slice
C2ST 0.511 (q_c), 0.514 (q_fc). On the 111,406 of quality_cuts.py BH q = 0.05 flags none: 43 sit at the p
floor 1/(n_cal + 1), and BH needs 57 there (count_bound.py gives the count instead).
FIGURES: loss.png, qq.png.
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
from astropy.table import Table
from scipy.stats import beta, false_discovery_control, ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score

from hubersed.detect.flow_model import build_flow
from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-12-12_factorized_outlier_flows"
flows = torch.load(OUT / "flows.pt", weights_only=False)

# %% Loss curves: mean negative log likelihood per epoch on the fit and stop sets; the dot marks
# the epoch that is kept.
names = [k for k in ("cont", "lines") if k in flows]
fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 3.5), squeeze=False)
for ax, k in zip(axes[0], names, strict=True):
    h, e = flows[k]["history"], flows[k]["best_epoch"]
    ax.plot(h["fit"], label="fit")
    ax.plot(h["stop"], label="stop")
    ax.plot(e, h["stop"][e], "ko")
    title = {
        "cont": "q_c(s_cont15)",
        "lines": "q_fc(s_15 | s_cont15)",
    }
    ax.set(title=title[k], xlabel="epoch")
axes[0, 0].set_ylabel("NLL")
axes[0, 0].legend()
fig.tight_layout()
fig.savefig(OUT / "loss.png", dpi=150)

# %% Step 4. Do the flows reproduce the stop-slice mocks (9,023, all of them)? Per-dimension KS and
# C2ST of flow samples against the mocks, as scripts/get_outliers_flow.py. q_fc draws one s_15 at
# each mock's own s_cont15, and its C2ST sees (s_15, s_cont15) pairs, so it tests the conditional.
lat, st = np.load(OUT / "latents.npz"), flows["settings"]
c, f = torch.from_numpy(lat["stop_c"]), torch.from_numpy(lat["stop_f"])
torch.manual_seed(0)
q = {}
for k, real, context in (("cont", c, None), ("lines", f, c)):
    q[k] = build_flow(
        "nsf",
        real.shape[1],
        st["hidden"],
        st["n_transforms"],
        st["num_bins"],
        context_features=None if context is None else context.shape[1],
    )
    q[k].load_state_dict(flows[k]["state"])
    q[k].eval()
    with torch.no_grad():
        samp = q[k].sample(len(real)) if context is None else q[k].sample(1, context=context)[:, 0]
    ks = [ks_2samp(samp[:, j], real[:, j]).statistic for j in range(real.shape[1])]
    if context is not None:
        samp, real = np.hstack([samp, context]), np.hstack([real, context])
    x, y = np.vstack([samp, real]), np.r_[np.zeros(len(real)), np.ones(len(real))]
    c2st = cross_val_score(
        HistGradientBoostingClassifier(max_iter=120, random_state=0), x, y, cv=3, scoring="accuracy"
    ).mean()
    print(f"{k}: KS max {max(ks):.3f}, median {np.median(ks):.3f}; C2ST {c2st:.3f}")


# %% Step 5. Scores (larger = more unusual) S_c = -log q_c, S_fc = -log q_fc and S = S_c + S_fc, and
# conformal p-values u = (1 + #{calibration S >= S_j}) / (n_cal + 1) (Bates+23). Code check: the
# p-values of a random half of the calibration mocks against the other half must be uniform. They
# share one calibration half, so the KS test compares the two halves' scores, not p with U(0, 1).
def scores(zc, zf):
    """Return the scores S, S_c and S_fc of standardised cont15 and 15latent latents."""
    zc, zf = torch.from_numpy(zc), torch.from_numpy(zf)
    with torch.no_grad():
        s_c = torch.cat([-q["cont"].log_prob(b) for b in zc.split(10000)]).numpy()
        s_fc = torch.cat(
            [
                -q["lines"].log_prob(b, context=a)
                for b, a in zip(zf.split(10000), zc.split(10000), strict=True)
            ]
        ).numpy()
    return {"S": s_c + s_fc, "S_c": s_c, "S_fc": s_fc}


def conformal_p(cal, s):
    """Return the conformal p-values of scores s against calibration scores cal."""
    return (1 + len(cal) - np.searchsorted(np.sort(cal), s, side="left")) / (len(cal) + 1)


desi = np.isin(lat["desi_tid"], np.load(OUT / "sample.npz")["target_id"])  # cuts of quality_cuts.py
cal_s = scores(lat["cal_c"], lat["cal_f"])
desi_s = scores(lat["desi_c"][desi], lat["desi_f"][desi])
order = np.random.default_rng(0).permutation(len(cal_s["S"]))
a, b = np.array_split(order, 2)
fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
for ax, (k, sc) in zip(axes, cal_s.items(), strict=True):
    u = np.sort(conformal_p(sc[a], sc[b]))
    m = np.arange(1, len(u) + 1)
    ax.fill_between(
        -np.log10(m / (len(u) + 1)),
        -np.log10(beta.ppf(0.025, m, len(u) + 1 - m)),
        -np.log10(beta.ppf(0.975, m, len(u) + 1 - m)),
        color="0.85",
    )
    ax.plot(-np.log10(m / (len(u) + 1)), -np.log10(u), ".", ms=2)
    ax.axline((0, 0), slope=1, color="k", lw=0.8)
    ax.set(title=k, xlabel="expected -log10 p")
    print(f"{k}: two-sample KS of the halves p = {ks_2samp(sc[a], sc[b]).pvalue:.3f}")
axes[0].set_ylabel("observed -log10 p")
fig.tight_layout()
fig.savefig(OUT / "qq.png", dpi=150)
u_desi = conformal_p(cal_s["S"], desi_s["S"])
print(f"DESI above every calibration score: {(u_desi == 1 / (len(cal_s['S']) + 1)).sum()}")
np.savez(OUT / "pvalues.npz", target_id=lat["desi_tid"][desi], u=u_desi, n_cal=len(cal_s["S"]))

# %% Step 6. Benjamini-Hochberg at q = 0.05 on the DESI p-values of S. Each flag is labelled by its
# part p-values: a part counts if its p is at most the BH cutoff p* = k* q / N.
u_c, u_fc = (conformal_p(cal_s[k], desi_s[k]) for k in ("S_c", "S_fc"))
flag = false_discovery_control(u_desi, method="bh") <= 0.05
p_star = flag.sum() * 0.05 / len(u_desi)
c_hit, l_hit = u_c[flag] <= p_star, u_fc[flag] <= p_star
label = np.select([c_hit & l_hit, c_hit, l_hit], ["both", "continuum", "lines"], "joint")
Table(
    {
        "TARGETID": lat["desi_tid"][desi][flag],
        "u": u_desi[flag],
        "u_c": u_c[flag],
        "u_fc": u_fc[flag],
        "label": label,
    }
).write(OUT / "flagged.csv", overwrite=True)
print(
    f"BH q = 0.05: {flag.sum()} of {len(u_desi)} flagged, p* = {p_star:.2e}; "
    + ", ".join(f"{k} {(label == k).sum()}" for k in ("continuum", "lines", "both", "joint"))
)
