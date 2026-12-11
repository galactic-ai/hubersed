"""At fixed normalization A, how the DESI S/N spectrum changes with rest-frame colour and redshift.

QUESTION: at fixed A (column norm), does the median per-pixel S/N, spec * sqrt(w), change with g - r and z?
HYPOTHESIS: none registered.
INPUTS: data/datasets/desi_sv3_bright_v1; results/2026-11-20_bgs_parent_selection/parent_bgs.npz;
data/fastspecfit_v4.0/fastspec-iron-sv3-bright.fits (SPECPHOT ABSMAG01_SDSS_G and _R).
SEED: none.
COMMAND: ``uv run python experiments/2026-12-10_snr_colour_z/analysis.py``.
RESULT: 2026-12-10, snr.txt. Yes. Blue to red tertile at fixed z, S/N at 3800-4500 A falls 2.0-2.4x;
low to high z at fixed colour, it falls 10-40%. At 7500-8500 A both change by 10% or less.
FIGURES: results/2026-12-10_snr_colour_z/snr_colour_z.png.
Assumptions: the fastspecfit colour stands for the true one; window values are medians of the median spectrum.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table, join, unique
from datasets import load_dataset

from hubersed.io.desi import DATASET
from hubersed.paths import PATHS
from hubersed.plotting.style import use_apj_style
from hubersed.sps.lsf import DESI_WAV

OUT = PATHS["RESULTS"] / "2026-12-10_snr_colour_z"
PARENT = PATHS["RESULTS"] / "2026-11-20_bgs_parent_selection" / "parent_bgs.npz"
VAC = PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits"
WINDOWS = ((3800, 4500), (5500, 6000), (7500, 8500))  # observed frame
HALF = 0.05  # half-width of each log10 A bin in dex
DESIGNS = ("colour at fixed z", "z at fixed colour")
OUT.mkdir(parents=True, exist_ok=True)


def stream(columns):
    """Yield numpy batches of ``columns`` from the spender Parquet dataset."""
    files = sorted(str(f) for f in (DATASET / "data").glob("*.parquet"))
    ds = load_dataset("parquet", data_files=files, split="train", streaming=True)
    return ds.select_columns(columns).with_format("numpy").iter(1024)


def tertile(x):
    """Return the tertile (0, 1 or 2) of each value of ``x``."""
    return np.searchsorted(np.quantile(x, [1 / 3, 2 / 3]), x, side="right")


# %% BGS parent with z and A; A bins at the 25th, 50th and 75th percentile of log10 A
batches = list(stream(["target_id", "z", "norm"]))
gal = Table({k: np.concatenate([b[k] for b in batches]) for k in ("target_id", "z", "norm")})
gal = join(gal, Table({"target_id": np.load(PARENT)["targetid"]}))
assert (gal["norm"] > 0).all()
gal["logA"] = np.log10(gal["norm"])
centres = np.percentile(gal["logA"], (25, 50, 75))

# %% fastspecfit g - r by TARGETID; failed fits have both magnitudes 0
vac = Table.read(VAC, hdu="SPECPHOT", unit_parse_strict="silent")
vac = vac["TARGETID", "ABSMAG01_SDSS_G", "ABSMAG01_SDSS_R"]
assert len(unique(vac, keys="TARGETID")) == len(vac), "TARGETID repeats in the VAC"
vac.rename_column("TARGETID", "target_id")
n_parent = len(gal)
gal = join(gal, vac, metadata_conflicts="silent")
gal = gal[(gal["ABSMAG01_SDSS_G"] != 0) & (gal["ABSMAG01_SDSS_R"] != 0)]
gal["gr"] = np.asarray(gal["ABSMAG01_SDSS_G"], float) - np.asarray(gal["ABSMAG01_SDSS_R"], float)
print(f"BGS parent {n_parent}, with a colour {len(gal)}; log10 A centres {np.round(centres, 4)}")

# %% groups: tertiles of colour at the middle z tertile, and of z at the middle colour tertile
groups = []
for a, c in enumerate(centres):
    t = gal[(gal["logA"] >= c - HALF) & (gal["logA"] < c + HALF)]
    for d, (fixed, split) in enumerate((("z", "gr"), ("gr", "z"))):
        mid = t[tertile(t[fixed]) == 1]
        part = tertile(mid[split])
        groups += [dict(a=a, d=d, k=k, members=mid[part == k]) for k in range(3)]

# %% median S/N spectrum of each group and its median in each window
sel = np.unique(np.concatenate([g["members"]["target_id"] for g in groups]))
snr = np.full((sel.size, DESI_WAV.size), np.nan, np.float32)
for b in stream(["target_id", "spec", "w"]):
    keep = np.isin(b["target_id"], sel)
    w = b["w"][keep]
    snr[np.searchsorted(sel, b["target_id"][keep])] = np.where(
        w > 0, b["spec"][keep] * np.sqrt(w), np.nan
    )
med = np.array(
    [np.nanmedian(snr[np.searchsorted(sel, g["members"]["target_id"])], axis=0) for g in groups]
)
win = [[np.nanmedian(m[(DESI_WAV >= lo) & (DESI_WAV <= hi)]) for m in med] for lo, hi in WINDOWS]

# %% table
tab = Table(
    {
        "A": [g["a"] for g in groups],
        "design": [DESIGNS[g["d"]] for g in groups],
        "t": [g["k"] for g in groups],
        "N": [len(g["members"]) for g in groups],
        "z min": [g["members"]["z"].min() for g in groups],
        "z max": [g["members"]["z"].max() for g in groups],
        "g-r min": [g["members"]["gr"].min() for g in groups],
        "g-r max": [g["members"]["gr"].max() for g in groups],
    }
    | {f"S/N {lo}-{hi}": v for (lo, hi), v in zip(WINDOWS, win, strict=True)}
)
for col in tab.colnames[4:]:
    tab[col].format = ".3f"
tab.write(OUT / "snr.txt", format="ascii.fixed_width_two_line", overwrite=True)

# %% figure
use_apj_style()
fig, ax = plt.subplots(3, 2, figsize=(7.1, 7.5), sharex=True)
for g, m in zip(groups, med, strict=True):
    x = g["members"]
    if g["d"] == 0:
        label = rf"${x['gr'].min():.2f} \le g-r \le {x['gr'].max():.2f}$"
    else:
        label = rf"${x['z'].min():.3f} \le z \le {x['z'].max():.3f}$"
    ax[g["a"], g["d"]].plot(DESI_WAV, m, lw=0.5, label=label)
for a, c in enumerate(centres):
    for d in range(2):
        ax[a, d].set_title(rf"$\log_{{10}} A = {c:.2f}$, {DESIGNS[d].replace('z', '$z$')}")
        ax[a, d].legend(loc="upper left")
    ax[a, 0].set_ylabel("median S/N per pixel")
for d in range(2):
    ax[-1, d].set_xlabel(r"observed wavelength [\AA]")
fig.savefig(OUT / "snr_colour_z.png")
