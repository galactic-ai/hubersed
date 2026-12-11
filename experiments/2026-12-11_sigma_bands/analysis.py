"""Why the log10 sigma residuals split into two bands, and what makes the stripes in z.

QUESTION: do the bands follow the fit, exposure, petal or camera; are the stripes structure or pipeline?
HYPOTHESIS: none registered.
INPUTS: results/2026-12-11_sigma_colour_z/sigma_colour_z.npz; data/datasets/desi_sv3_bright_v1;
data/desi_dr1/zpix-sv3-bright.fits; data/sv3_bright_coadds; data/iron_tiles/tiles-iron.csv.
SEED: none.
COMMAND: ``uv run python experiments/2026-12-11_sigma_bands/analysis.py``.
RESULT: 2026-12-11, sigma_bands.txt. Bands follow the number of exposures (noisier band: 0.98 of one
exposure, under 0.09 of four or more), in every log A decile, petal and camera. Stripes are structure.
FIGURES: results/2026-12-11_sigma_bands/ exposure.png, camera.png, nz_patches.png.
Assumptions: bands split at the 7500-8500 A histogram trough; IN_COADD marks coadd exposures.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import CartesianRepresentation, SkyCoord
from astropy.io import fits
from astropy.table import Table, join, unique
from datasets import load_dataset
from matplotlib.colors import LogNorm
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.stats import binned_statistic

from hubersed.io.desi import DATASET
from hubersed.paths import PATHS
from hubersed.plotting.style import use_apj_style
from hubersed.sps.lsf import DESI_WAV

OUT = PATHS["RESULTS"] / "2026-12-11_sigma_bands"
SIGMA = PATHS["RESULTS"] / "2026-12-11_sigma_colour_z" / "sigma_colour_z.npz"
ZPIX = PATHS["DATA"] / "desi_dr1" / "zpix-sv3-bright.fits"
COADD = sorted((PATHS["DATA"] / "sv3_bright_coadds").glob("coadd-*.fits"))[0]
TILES = PATHS["DATA"] / "iron_tiles" / "tiles-iron.csv"
DZ = 0.002  # n(z) bin width
SMOOTH = 5  # bins, Gaussian sigma of the smooth n(z) and median residual
OUT.mkdir(parents=True, exist_ok=True)
lines = []


def say(text=""):
    """Print ``text`` and keep it for sigma_bands.txt."""
    print(text)
    lines.append(text)


def table(title, key, rows=slice(None)):
    """Say N, the upper band fraction and the median residual per window in each group of ``key``."""
    t = Table(
        [key[rows], upper[rows].astype(float), *res[rows].T], names=["group", "upper", *wname]
    )
    g = t.group_by("group")
    out = g.groups.aggregate(np.median)
    out["upper"] = [grp["upper"].mean() for grp in g.groups]
    out.add_column(np.diff(g.groups.indices), name="N", index=1)
    for c in ["upper", *wname]:
        out[c].format = "+.3f"
    say(f"{title}: upper = upper band fraction, windows = median residual")
    say("\n".join(out.pformat(max_lines=-1, max_width=-1)))


# %% fit (i) residuals and the two bands at 7500-8500 A
d = np.load(SIGMA)
tid, z, logA, coef = d["target_id"], d["z"], d["log10_norm"], d["coef_i"]
res = d["window_log10_sigma"] - (coef[:, 0] + coef[:, 1] * logA[:, None])
wname = [f"{int(lo)}-{int(hi)}" for lo, hi in d["window"]]
mid = np.arange(-0.5, 0.5, 0.005) + 0.0025
h = gaussian_filter1d(np.histogram(res[:, 2], mid - 0.0025)[0].astype(float), 2)
pk = find_peaks(h, prominence=0.05 * h.max())[0]
a, b = np.sort(pk[np.argsort(h[pk])[-2:]])
trough = mid[a + np.argmin(h[a : b + 1])]
upper = res[:, 2] > trough
say(f"BGS parent {tid.size}. 7500-8500 A residual: 0.005 dex bins, smoothed by 2 bins,")
say(f"modes {mid[a]:+.3f} {mid[b]:+.3f}, trough {trough:+.3f}, upper fraction {upper.mean():.3f}")

# %% (a) residual against log A
say()
edges = np.quantile(logA, np.linspace(0, 1, 11))
table("(a) log A deciles, by lower edge", np.round(edges[np.searchsorted(edges[1:-1], logA)], 3))

# %% (b) exposures in the coadd, matched by TARGETID
zt = Table.read(ZPIX, hdu="ZCATALOG", memmap=True, unit_parse_strict="silent")
zt = zt["TARGETID", "Z", "COADD_NUMEXP", "COADD_EXPTIME", "TARGET_RA", "TARGET_DEC"]
assert len(unique(zt, keys="TARGETID")) == len(zt), "TARGETID repeats in ZCATALOG"
ef = Table.read(ZPIX, hdu="EXP_FIBERMAP", memmap=True, unit_parse_strict="silent")
ef = ef[ef["IN_COADD_B"] | ef["IN_COADD_R"] | ef["IN_COADD_Z"]]["TARGETID", "PETAL_LOC"]
ef = ef.group_by("TARGETID")
pet = ef.groups.aggregate(np.min)
pet["PETAL_MAX"] = ef["PETAL_LOC"].groups.aggregate(np.max)
pet["N_IN_COADD"] = np.diff(ef.groups.indices)
parent = Table({"TARGETID": tid, "row": np.arange(tid.size)})
cat = join(join(parent, zt), pet, metadata_conflicts="silent")
cat.sort("row")
assert len(cat) == tid.size and np.allclose(cat["Z"], z, atol=1e-6), "parent not matched"
nexp, texp = np.asarray(cat["COADD_NUMEXP"]), np.asarray(cat["COADD_EXPTIME"])
say()
use_apj_style()
table("(b) COADD_NUMEXP", nexp)
fig, ax = plt.subplots(3, 2, figsize=(7.1, 7.5), sharey="row", layout="constrained")
for m in range(3):
    ax[m, 0].hist2d(np.log10(texp), res[:, m], bins=100, norm=LogNorm(), cmap="viridis")
    ax[m, 1].hist2d(
        nexp, res[:, m], bins=[np.arange(nexp.max() + 1) + 0.5, 100], norm=LogNorm(), cmap="viridis"
    )
    ax[m, 0].set_ylabel(rf"$\Delta \log_{{10}} \sigma$, {wname[m]} \AA")
    ax[m, 0].set_xlabel(r"$\log_{10}$ COADD\_EXPTIME [s]")
    ax[m, 1].set_xlabel(r"COADD\_NUMEXP")
fig.savefig(OUT / "exposure.png")

# %% (c) petal of the coadd exposures
petal, one = np.asarray(cat["PETAL_LOC"]), np.asarray(cat["PETAL_LOC"] == cat["PETAL_MAX"])
say()
say(
    f"(c) in-coadd exposures equal COADD_NUMEXP for {(cat['N_IN_COADD'] == nexp).sum()} of {tid.size}"
)
table("(c) single-petal targets, by petal", petal, one)

# %% (d) camera ranges and the mean log10 sigma spectrum of each band
with fits.open(COADD, memmap=True) as hdul:
    cam = {c: (hdul[f"{c}_WAVELENGTH"].data[0], hdul[f"{c}_WAVELENGTH"].data[-1]) for c in "BRZ"}
say()
say(
    f"(d) camera ranges from {COADD.name}: "
    + ", ".join(f"{c} {lo:.1f}-{hi:.1f} A" for c, (lo, hi) in cam.items())
)
files = sorted(str(f) for f in (DATASET / "data").glob("*.parquet"))
ds = load_dataset("parquet", data_files=files, split="train", streaming=True)
s, n, at = np.zeros((2, DESI_WAV.size)), np.zeros((2, DESI_WAV.size)), 0
for b in ds.select_columns(["target_id", "norm", "w"]).with_format("numpy").iter(batch_size=4096):
    keep = np.isin(b["target_id"], tid)
    up = upper[at : at + keep.sum()]
    assert (b["target_id"][keep] == tid[at : at + keep.sum()]).all(), "rows not in npz order"
    at += keep.sum()
    w = b["w"][keep]
    with np.errstate(divide="ignore"):
        ls = np.log10(b["norm"][keep, None] / np.sqrt(w))
    for g in (0, 1):
        sel = (w > 0) & (up == g)[:, None]
        s[g] += np.where(sel, ls, 0).sum(0)
        n[g] += sel.sum(0)
assert at == tid.size
mean = s / n
diff = mean[1] - mean[0]
B, R, Z = cam["B"], cam["R"], cam["Z"]
regions = {
    "b": (B[0], R[0]),
    "b/r": (R[0], B[1]),
    "r": (B[1], Z[0]),
    "r/z": (Z[0], R[1]),
    "z": (R[1], Z[1]),
}
diffs = [np.nanmedian(diff[(DESI_WAV >= lo) & (DESI_WAV <= hi)]) for lo, hi in regions.values()]
say(
    "upper minus lower mean log10 sigma, median per camera region: "
    + ", ".join(f"{k} {v:+.3f}" for k, v in zip(regions, diffs, strict=True))
)
fig, ax = plt.subplots(2, 1, figsize=(7.1, 4.5), sharex=True, layout="constrained")
ax[0].plot(DESI_WAV, mean[1], lw=0.4, label="upper")
ax[0].plot(DESI_WAV, mean[0], lw=0.4, label="lower")
ax[0].set_ylabel(r"mean $\log_{10} \sigma$")
ax[0].legend()
ax[1].plot(DESI_WAV, diff, lw=0.4, color="k")
ax[1].set(xlabel=r"observed wavelength [\AA]", ylabel="upper - lower [dex]")
for x in (R[0], B[1], Z[0], R[1]):
    for a_ in ax:
        a_.axvline(x, color="0.5", ls="--", lw=0.6)
fig.savefig(OUT / "camera.png")

# %% (e) n(z) per sky patch
tiles = Table.read(TILES, format="ascii.csv")
tiles = tiles[(tiles["SURVEY"] == "sv3") & (tiles["PROGRAM"] == "bright")]
xyz = SkyCoord(tiles["TILERA"], tiles["TILEDEC"], unit="deg").cartesian.xyz.value.T
lab = (
    fcluster(linkage(xyz, "single"), 2 * np.sin(np.radians(0.5)), criterion="distance") - 1
)  # chord of 1 deg
cen = SkyCoord(
    CartesianRepresentation(*np.array([xyz[lab == k].mean(0) for k in range(lab.max() + 1)]).T)
)
patch, sep, _ = SkyCoord(cat["TARGET_RA"], cat["TARGET_DEC"], unit="deg").match_to_catalog_sky(cen)
npp = np.bincount(patch)
say()
say(
    f"(e) {len(tiles)} SV3 bright tiles in {len(cen)} patches (1 deg friends-of-friends); "
    f"max galaxy distance from its patch centre {sep.deg.max():.2f} deg"
)
assert (z >= 0).all() and (z < 0.6).all()
zedges = np.arange(0, 0.6 + DZ / 2, DZ)
nz = np.histogram(z, zedges)[0]
nzp = np.histogram2d(patch, z, [np.arange(len(cen) + 1) - 0.5, zedges])[0]
exc = nz - gaussian_filter1d(nz.astype(float), SMOOTH)
excp = nzp - gaussian_filter1d(nzp.astype(float), SMOOTH, axis=1)
pk = find_peaks(exc, distance=3)[0]
say(f"8 largest n(z) spikes ({DZ} bins, smooth = Gaussian of {SMOOTH} bins): share of the excess")
say("from the top patch, and that patch's share of all galaxies")
for j in np.sort(pk[np.argsort(exc[pk])[-8:]]):
    k = np.argmax(excp[:, j])
    say(
        f"z {zedges[j] + DZ / 2:.3f}: {excp[k, j] / exc[j]:.2f} from patch {k}, which holds {npp[k] / tid.size:.3f}"
    )
fig, ax = plt.subplots(7, 1, figsize=(7.1, 8.5), sharex=True, layout="constrained")
ax[0].stairs(nz, zedges, color="k", label="BGS parent")
for a_, k in zip(ax[1:], np.argsort(npp)[::-1][:6], strict=True):
    a_.stairs(nzp[k], zedges, label=f"patch {k}, N = {npp[k]}")
for a_ in ax:
    a_.set_ylabel("N")
    a_.legend(loc="upper right", fontsize=7)
ax[-1].set_xlabel("$z$")
fig.savefig(OUT / "nz_patches.png")

# %% (f) median residual against the n(z) spikes, in z bins with at least 100 galaxies
ok = nz >= 100
zmed = binned_statistic(z, res.T, "median", bins=zedges).statistic.T[ok]
dn = (nz / gaussian_filter1d(nz.astype(float), SMOOTH) - 1)[ok]
say()
for m in range(3):
    dm = zmed[:, m] - gaussian_filter1d(zmed[:, m], SMOOTH)
    say(
        f"(f) {wname[m]}: r(n(z) spike, median residual offset) {np.corrcoef(dn, dm)[0, 1]:+.3f}, over {ok.sum()} bins"
    )
(OUT / "sigma_bands.txt").write_text("\n".join(lines) + "\n")
