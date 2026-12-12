"""Check the calibration of the flow p(s | log10 A) on the test split.

QUESTION: is the sigma flow calibrated on held-out latents, overall and at fixed log10 A?
HYPOTHESIS: none registered.
INPUTS: results/2026-12-11_sigma_flow/latents.npz and flow.pt (fit.py); data/desi_dr1/zpix-sv3-bright.fits.
SEED: 0, for the one flow draw per test spectrum and the 5,000 spectra x 1,000 draws of the coverage.
COMMAND: ``uv run python experiments/2026-12-11_sigma_flow/calibration.py``.
RESULT: 2026-12-11, 10x128 flow. C2ST 0.536 (3+ exposures 0.54-0.61); |z|^2 PIT excess at 1;
coverage under the diagonal above 0.7.
FIGURES: pit.png, c2st.png, corner.png, coverage.png; calibration.txt.
Assumptions: test split only; log10 A tertiles over the test split; C2ST as in
scripts/get_outliers_flow.py (accuracy, HistGradientBoosting with 120 iterations), but 3 shuffled folds.
"""

# %%
import corner
import matplotlib.pyplot as plt
import numpy as np
import torch
from astropy.table import Table, join
from scipy.stats import chi2, kstest, norm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from hubersed.detect.utils import load_flow_checkpoint
from hubersed.paths import PATHS
from hubersed.plotting.style import use_apj_style

OUT = PATHS["RESULTS"] / "2026-12-11_sigma_flow"
lat = np.load(OUT / "latents.npz")
nde, ck = load_flow_checkpoint(OUT / "flow.pt", map_location="cpu")
te = lat["split"] == "test"
s, loga = lat["s"][te], lat["log10_A"][te]
dim = s.shape[1]
nde.to("mps")
c = torch.from_numpy((loga[:, None] - ck["log10_A_mean"]) / ck["log10_A_std"]).float().to("mps")
zt = Table.read(
    PATHS["DATA"] / "desi_dr1" / "zpix-sv3-bright.fits", hdu="ZCATALOG", unit_parse_strict="silent"
)
cat = join(
    Table({"TARGETID": lat["target_id"][te], "row": np.arange(te.sum())}),
    zt["TARGETID", "COADD_NUMEXP"],
)
cat.sort("row")
assert np.array_equal(cat["TARGETID"], lat["target_id"][te])
nexp = np.minimum(cat["COADD_NUMEXP"], 3)  # 3 stands for 3 or more

# %% PIT through the flow: z = f(s; log A) is standard normal if the flow is calibrated
with torch.no_grad():
    z = nde.transform_to_noise(torch.from_numpy(s).float().to("mps"), context=c).cpu().numpy()
pit = np.column_stack([norm.cdf(z), chi2.cdf((z**2).sum(1), dim)])
tert = np.digitize(loga, np.percentile(loga, [100 / 3, 200 / 3]))
names = [f"z{i}" for i in range(dim)] + [r"$|z|^2$"]
tab = Table({"PIT": [n.strip("$") for n in names]})
for k, label in enumerate(("low", "mid", "high")):
    tab[f"KS D, log A {label}"] = [
        kstest(pit[tert == k, j], "uniform").statistic for j in range(dim + 1)
    ]
    tab[f"KS D, log A {label}"].format = ".4f"

# %% classifier two-sample test, real (s, log A) against one draw per test spectrum at its log A
torch.manual_seed(0)
with torch.no_grad():
    draw = nde.sample(1, context=c)[:, 0].cpu().numpy()
x = np.vstack([np.column_stack([s, loga]), np.column_stack([draw, loga])])
y = np.r_[np.zeros(len(s)), np.ones(len(s))]
p_draw = cross_val_predict(
    HistGradientBoostingClassifier(max_iter=120, random_state=0),
    x,
    y,
    cv=StratifiedKFold(3, shuffle=True, random_state=0),
    method="predict_proba",
)[:, 1]
right = ((p_draw > 0.5) == y).reshape(2, -1).mean(0)  # per test spectrum, its real and drawn row
acc = Table({"exposures": ["1", "2", "3+"]})
for k, label in enumerate(("low", "mid", "high")):
    acc[f"C2ST accuracy, log A {label}"] = [
        right[(nexp == n) & (tert == k)].mean() for n in (1, 2, 3)
    ]
    acc[f"C2ST accuracy, log A {label}"].format = ".3f"
lines = [*tab.pformat(max_width=-1), "", f"C2ST accuracy, all: {right.mean():.4f}", ""]
(OUT / "calibration.txt").write_text("\n".join(lines + acc.pformat(max_width=-1)) + "\n")

# %% expected coverage: rank of each test latent's log p among 1,000 draws at its log A
rng = np.random.default_rng(0)
sub = rng.choice(len(s), 5000, replace=False)
alpha = []
with torch.no_grad():
    for b in np.array_split(sub, 50):
        cb, sb = c[torch.from_numpy(b)], torch.from_numpy(s[b]).float().to("mps")
        d = nde.sample(1000, context=cb)
        lp_d = nde.log_prob(d.reshape(-1, dim), context=cb.repeat_interleave(1000, 0))
        lp_s = nde.log_prob(sb, context=cb)
        alpha.append((lp_d.reshape(len(b), 1000) > lp_s[:, None]).float().mean(1).cpu().numpy())
alpha = np.concatenate(alpha)  # smallest highest-density level that holds the true latent

# %% PIT histograms per component and for |z|^2, by log A tertile
use_apj_style()
fig, axes = plt.subplots(3, 4, figsize=(12, 7), sharex=True, sharey=True)
for j, ax in enumerate(axes.flat[: dim + 1]):
    for k, label in enumerate(("low", "mid", "high")):
        ax.hist(pit[tert == k, j], bins=20, range=(0, 1), density=True, histtype="step",
                color=f"C{k}", label=f"log A {label}")  # fmt: skip
    ax.axhline(1, color="k", lw=0.6)
    ax.set_title(names[j])
axes.flat[-1].axis("off")
axes.flat[0].legend(loc="lower left")
fig.supxlabel("PIT")
fig.supylabel("density")
fig.savefig(OUT / "pit.png", dpi=150, bbox_inches="tight")

# %% C2ST accuracy against log A, by exposure count
edges = np.percentile(loga, np.linspace(0, 100, 11))
mid = 0.5 * (edges[1:] + edges[:-1])
fig, ax = plt.subplots(figsize=(6, 4))
for n, label in zip((1, 2, 3), ("1", "2", "3+"), strict=True):
    sel = nexp == n
    k = np.clip(np.digitize(loga[sel], edges[1:-1]), 0, 9)
    ax.plot(mid, [right[sel][k == i].mean() for i in range(10)], "o-", label=f"exposures {label}")
ax.axhline(0.5, color="k", lw=0.6)
ax.set_xlabel(r"$\log_{10} A$")
ax.set_ylabel("C2ST accuracy")
ax.legend()
fig.savefig(OUT / "c2st.png", dpi=150, bbox_inches="tight")

# %% latents of the test split against one flow draw each, on shared bins over both sets
lims = list(zip(np.minimum(s.min(0), draw.min(0)), np.maximum(s.max(0), draw.max(0)), strict=True))
kw = {"bins": 40, "range": lims, "plot_datapoints": False}
fig = corner.corner(s, color="0.3", labels=[f"s{i}" for i in range(dim)], **kw)
corner.corner(draw, fig=fig, color="C3", **kw)
fig.savefig(OUT / "corner.png", dpi=100, bbox_inches="tight")

# %% expected coverage: fraction of test latents inside the flow's highest-density region of
# credibility alpha, against alpha, by log A tertile
levels = np.linspace(0, 1, 101)
fig, ax = plt.subplots(figsize=(4.5, 4.5))
for k, label in enumerate(("low", "mid", "high")):
    a = alpha[tert[sub] == k]
    ax.plot(levels, [(a <= lv).mean() for lv in levels], color=f"C{k}", label=f"log A {label}")
ax.plot([0, 1], [0, 1], color="k", lw=0.6, ls="--")
ax.set_xlabel("credibility level")
ax.set_ylabel("expected coverage")
ax.legend()
fig.savefig(OUT / "coverage.png", dpi=150, bbox_inches="tight")
