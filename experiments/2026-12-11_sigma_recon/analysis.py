"""Reconstruct log10 sigma of the test split with the 10-latent sigma autoencoder.

QUESTION: how well does the autoencoder reconstruct log10 sigma, by exposure count and by norm?
HYPOTHESIS: none registered.
INPUTS: data/checkpoints/spender_desi_logsigma_10latent.pt; test split of desi_bgs_logsigma_v1;
data/desi_dr1/zpix-sv3-bright.fits (COADD_NUMEXP).
SEED: 0, for the 10 example spectra per exposure group.
COMMAND: ``uv run python experiments/2026-12-11_sigma_recon/analysis.py``.
RESULT: 2026-12-11, recon.txt. Per-spectrum rms residual median 0.015-0.020 dex (p84 at most
0.027), median residual about +0.001 dex; no change across log A tertiles.
FIGURES: residual_wave.png, residual_hist.png, examples.png; recon.txt.
Assumptions: z = 0 as in training; residuals only on pixels with w > 0 and model coverage; float32 on
MPS.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np
import torch
from astropy.table import Table, join
from spender import load_model
from spender.data.desi import DESI

from hubersed.io.parquet import read_columns
from hubersed.paths import PATHS
from hubersed.plotting.style import use_apj_style

OUT = PATHS["RESULTS"] / "2026-12-11_sigma_recon"
OUT.mkdir(parents=True, exist_ok=True)
WAVE = DESI._wave_obs.numpy()

# %% test spectra, grouped by exposure count (1, 2, 3 or more) and by log10 norm tertile
d = read_columns(
    PATHS["DATA"] / "datasets" / "desi_bgs_logsigma_v1",
    ["spec", "w", "norm", "target_id"],
    split="test",
)
zt = Table.read(
    PATHS["DATA"] / "desi_dr1" / "zpix-sv3-bright.fits", hdu="ZCATALOG", unit_parse_strict="silent"
)
cat = join(
    Table({"TARGETID": d["target_id"], "row": np.arange(d["norm"].size)}),
    zt["TARGETID", "COADD_NUMEXP"],
)
cat.sort("row")
assert np.array_equal(cat["TARGETID"], d["target_id"])
loga = np.log10(d["norm"])
groups = {
    "exposures": (np.minimum(cat["COADD_NUMEXP"], 3) - 1, ["1", "2", "3+"]),
    "log A tertile": (
        np.digitize(loga, np.percentile(loga, [100 / 3, 200 / 3])),
        ["low", "mid", "high"],
    ),
}

# %% residual = reconstructed minus true log10 sigma, NaN off the used pixels
path = str(PATHS["DATA"] / "checkpoints" / "spender_desi_logsigma_10latent.pt")
model = load_model(path, DESI(), map_location="cpu", weights_only=False).float().eval().to("mps")
res = np.full(d["spec"].shape, np.nan, np.float32)
with torch.no_grad():
    for i in range(0, len(res), 512):
        y = torch.from_numpy(d["spec"][i : i + 512]).to("mps")
        _, _, y_, valid = model._forward(y, z=torch.zeros(len(y), device="mps"), normalize=False)
        use = (d["w"][i : i + 512] > 0) & valid.cpu().numpy()
        res[i : i + 512][use] = (y_ - y).cpu().numpy()[use]
med, rms = np.nanmedian(res, axis=1), np.sqrt(np.nanmean(res**2, axis=1))

# %% table of per-spectrum median and rms residual by group
rows = []
for gname, (g, labels) in groups.items():
    for k, label in enumerate(labels):
        s = g == k
        rows.append(
            (
                gname,
                label,
                s.sum(),
                *np.percentile(med[s], [16, 50, 84]),
                *np.percentile(rms[s], [50, 84]),
            )
        )
tab = Table(
    rows=rows,
    names=("group", "bin", "N", "median p16", "median p50", "median p84", "rms p50", "rms p84"),
)
for c in tab.colnames[3:]:
    tab[c].format = ".4f"
tab.write(OUT / "recon.txt", format="ascii.fixed_width_two_line", overwrite=True)

# %% residual against wavelength: median and 16-84 range over spectra, per group
use_apj_style()
fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, sharey=True)
for ax, (gname, (g, labels)) in zip(axes, groups.items(), strict=True):
    for k, label in enumerate(labels):
        lo, mid, hi = np.nanpercentile(res[g == k], [16, 50, 84], axis=0)
        ax.fill_between(WAVE, lo, hi, color=f"C{k}", alpha=0.2, lw=0)
        ax.plot(WAVE, mid, color=f"C{k}", lw=0.6, label=label)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel(r"$\Delta \log_{10}\sigma$")
    ax.legend(title=gname, loc="upper right", ncol=3)
axes[-1].set_xlabel(r"observed wavelength [\AA]")
fig.savefig(OUT / "residual_wave.png", dpi=150, bbox_inches="tight")

# %% histograms of the per-spectrum median and rms residual, per group
fig, axes = plt.subplots(2, 2, figsize=(10, 6))
for j, (gname, (g, labels)) in enumerate(groups.items()):
    for k, label in enumerate(labels):
        for i, x in enumerate((med, rms)):
            axes[i, j].hist(
                x[g == k], bins=100, histtype="step", density=True, color=f"C{k}", label=label
            )
    axes[0, j].legend(title=gname)
    axes[0, j].set_xlabel(r"median $\Delta \log_{10}\sigma$ per spectrum")
    axes[1, j].set_xlabel(r"rms $\Delta \log_{10}\sigma$ per spectrum")
fig.tight_layout()
fig.savefig(OUT / "residual_hist.png", dpi=150, bbox_inches="tight")

# %% 10 random spectra per exposure group, true and reconstructed log10 sigma
g, labels = groups["exposures"]
rng = np.random.default_rng(0)
fig, axes = plt.subplots(10, 3, figsize=(15, 18), sharex=True)
for k, label in enumerate(labels):
    axes[0, k].set_title(f"exposures {label}")
    for r, i in enumerate(rng.choice(np.flatnonzero(g == k), 10, replace=False)):
        ok = np.isfinite(res[i])
        axes[r, k].plot(WAVE[ok], d["spec"][i, ok], color="0.5", lw=0.5)
        axes[r, k].plot(WAVE[ok], d["spec"][i, ok] + res[i, ok], color=f"C{k}", lw=0.5)
axes[-1, 1].set_xlabel(r"observed wavelength [\AA]")
fig.supylabel(r"$\log_{10}\sigma$")
fig.savefig(OUT / "examples.png", dpi=120, bbox_inches="tight")
