"""How the DESI noise sigma changes with redshift and colour at fixed normalization A.

QUESTION: at fixed A, how much do z and colour c move log10 sigma, sigma = norm / sqrt(w)?
HYPOTHESIS: none registered.
INPUTS: data/datasets/desi_sv3_bright_v1; results/2026-11-20_bgs_parent_selection/parent_bgs.npz.
SEED: none.
COMMAND: ``uv run python experiments/2026-12-11_sigma_colour_z/analysis.py``.
RESULT: 2026-12-11, sigma_colour_z.txt. Little: z and c shift log sigma by 0.008-0.025 dex at fixed A,
against 0.12-0.135 dex scatter. The bimodal residuals are traced in 2026-12-11_sigma_bands.
FIGURES: results/2026-12-11_sigma_colour_z/sigma_colour_z.png.
Assumptions: log sigma is linear in log A, z and c; window medians stand for each window.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset
from matplotlib.colors import LogNorm

from hubersed.io.desi import DATASET
from hubersed.paths import PATHS
from hubersed.plotting.style import use_apj_style
from hubersed.sps.lsf import DESI_WAV

OUT = PATHS["RESULTS"] / "2026-12-11_sigma_colour_z"
PARENT = PATHS["RESULTS"] / "2026-11-20_bgs_parent_selection" / "parent_bgs.npz"
WINDOWS = ((3800, 4500), (5500, 6000), (7500, 8500))  # observed frame
OUT.mkdir(parents=True, exist_ok=True)


def median_in(x, mask):
    """Return the median of each row of ``x`` over the pixels where ``mask`` is true."""
    return np.nanmedian(np.where(mask, x, np.nan), axis=1)


def fit(y, *cols):
    """Fit ``y`` on a constant and ``cols`` by least squares. Return coefficients, residuals, R2."""
    X = np.column_stack([np.ones_like(y), *cols])
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ coef
    return coef, res, 1 - res.var() / y.var()


# %% per galaxy: z, A, median spec over rest 4000-4500 A (for c) and window medians of log10 sigma
parent = np.load(PARENT)["targetid"]
files = sorted(str(f) for f in (DATASET / "data").glob("*.parquet"))
ds = load_dataset("parquet", data_files=files, split="train", streaming=True)
tid, z, norm, blue, logsig = [], [], [], [], []
for b in ds.select_columns(["target_id", "z", "norm", "spec", "w"]).with_format("numpy").iter(1024):
    keep = np.isin(b["target_id"], parent)
    spec, w, zz, nn = (b[k][keep] for k in ("spec", "w", "z", "norm"))
    with np.errstate(divide="ignore"):
        ls = np.log10(nn[:, None] / np.sqrt(w))
    rest = DESI_WAV / (1 + zz[:, None])
    logsig.append(
        np.column_stack(
            [median_in(ls, (w > 0) & (DESI_WAV >= lo) & (DESI_WAV <= hi)) for lo, hi in WINDOWS]
        )
    )
    blue.append(median_in(spec, (w > 0) & (rest >= 4000) & (rest <= 4500)))
    tid.append(b["target_id"][keep])
    z.append(zz)
    norm.append(nn)
tid, z, norm, blue, logsig = (np.concatenate(x) for x in (tid, z, norm, blue, logsig))
assert np.unique(tid).size == tid.size == parent.size, "parent rows missing or repeated"
logA = np.log10(norm)
with np.errstate(invalid="ignore"):
    c = -2.5 * np.log10(blue)

# %% fit (i) log sigma on log A and fit (ii) on log A, z and c, per window
rows = [
    f"BGS parent {tid.size}; no positive blue median {(~(blue > 0)).sum()}",
    "Shift: fit (ii) coefficient times the p5-p95 range of z or c. rms: residuals of fit (ii).",
    f"{'window':>9s} {'N':>6s} {'R2 (i)':>7s} {'dR2':>7s} {'shift z':>7s} {'shift c':>7s} {'rms':>7s}",
]
coef_i, resid_i, used = [], [], []
for m, (lo, hi) in enumerate(WINDOWS):
    ok = np.isfinite(logsig[:, m]) & np.isfinite(c)
    y = logsig[ok, m]
    a, r1, R1 = fit(y, logA[ok])
    b, r2, R2 = fit(y, logA[ok], z[ok], c[ok])
    dz, dc = (np.diff(np.percentile(x[ok], [5, 95]))[0] for x in (z, c))
    rows.append(
        f"{lo}-{hi} {ok.sum():6d} {R1:7.4f} {R2 - R1:7.4f} {b[2] * dz:7.4f} {b[3] * dc:7.4f} {r2.std():7.4f}"
    )
    coef_i.append(a)
    resid_i.append(r1)
    used.append(ok)
print("\n".join(rows))
(OUT / "sigma_colour_z.txt").write_text("\n".join(rows) + "\n")
np.savez(
    OUT / "sigma_colour_z.npz",
    target_id=tid,
    z=z,
    log10_norm=logA,
    colour=c,
    window=np.array(WINDOWS),
    window_log10_sigma=logsig,
    coef_i=np.array(coef_i),
)

# %% figure: residuals of fit (i) against z and against c
use_apj_style()
fig, ax = plt.subplots(3, 2, figsize=(7.1, 7.5), sharey="row")
for m, (lo, hi) in enumerate(WINDOWS):
    for k, (x, name) in enumerate(((z, "$z$"), (c, "$c$"))):
        ax[m, k].hist2d(x[used[m]], resid_i[m], bins=100, norm=LogNorm(), cmap="viridis")
        ax[m, k].set_xlabel(name)
    ax[m, 0].set_ylabel(rf"$\Delta \log_{{10}} \sigma$, {lo}-{hi} \AA")
fig.savefig(OUT / "sigma_colour_z.png")
