"""Cut the scored DESI sample (S/N > 3, from fit.py) to the scope of the outlier test.

The cuts are those of the paper's sample section, applied to DESI only; the mocks stay wide by
design. Each cell prints the number left.
COMMAND: ``uv run python experiments/2026-12-12_factorized_outlier_flows/sample.py``.
"""

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.stats import chi2

from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-12-12_factorized_outlier_flows"
tid = np.load(OUT / "latents.npz")["desi_tid"]
print(f"S/N > 3: {len(tid)}")

# %% Parent. The SV3 BGS Bright and Faint parent of 2026-11-20_bgs_parent_selection (redshift
# success and range of Hahn et al. 2023, fibre status, ZWARN, SPECTYPE GALAXY).
parent = np.load(PATHS["RESULTS"] / "2026-11-20_bgs_parent_selection" / "parent_bgs.npz")
tid = tid[np.isin(tid, parent["targetid"])]
print(f"BGS parent: {len(tid)}")

# %% Cut 1. A row in the FastSpecFit Iron VAC v4.0, fastspec-iron-sv3-bright.
vac = Table.read(
    PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits", hdu="METADATA"
)
tid = tid[np.isin(tid, vac["TARGETID"])]
print(f"FastSpecFit v4.0 row: {len(tid)}")

# %% Cut 2. VAC redshift in 0.01 <= z <= 0.6, the redshift range of the mocks.
z = dict(zip(vac["TARGETID"], vac["Z"], strict=True))
tid = tid[[0.01 <= z[t] <= 0.6 for t in tid]]
print(f"VAC z in 0.01-0.6: {len(tid)}")

# %% Cut 3. No Gaia DR4 source in the fibre (gaia_xmatch.py) moves. T is the chi2 of
# (parallax - tentative_parallax_bias, pmra, pmdec) against zero with the Gaia covariance, and each
# target keeps its largest T. Galaxies are wider than chi2(3): good fits (astrometric_gof_al <= 3,
# Gaia DR4 data model) take chi2(3) scaled to their median, the rest their own quantile. The
# false-rejection rate is 1e-4. A null bias takes the CRF4 median, -0.046 mas (Hernandez et al.).
g = Table.read(OUT / "gaia_dr4.fits", mask_invalid=False)
g = g[np.isin(g["TARGETID"], tid)]
plx = g["parallax"] - np.nan_to_num(g["tentative_parallax_bias"], nan=-0.046)
u = np.stack(
    [plx / g["parallax_error"], g["pmra"] / g["pmra_error"], g["pmdec"] / g["pmdec_error"]], 1
)
corr = np.ones((len(g), 3, 3))
corr[:, 0, 1] = corr[:, 1, 0] = g["parallax_pmra_corr"]
corr[:, 0, 2] = corr[:, 2, 0] = g["parallax_pmdec_corr"]
corr[:, 1, 2] = corr[:, 2, 1] = g["pmra_pmdec_corr"]
ok = np.isfinite(u).all(1)
g, T = g[ok], np.einsum("ni,nij,nj->n", u[ok], np.linalg.inv(corr[ok]), u[ok])
o = np.argsort(-T)
_, first = np.unique(g["TARGETID"][o], return_index=True)
g, T = g[o][first], T[o][first]
good = g["astrometric_gof_al"] <= 3
cut = np.where(
    good, np.median(T[good]) / chi2.median(3) * chi2.isf(1e-4, 3), np.quantile(T[~good], 1 - 1e-4)
)
tid = tid[~np.isin(tid, g["TARGETID"][T > cut])]
print(f"Gaia DR4 in-fibre motion ({len(g)} tested): {len(tid)}")

# %% Cut 4. No AGN of a kind the model cannot make, from the FastSpecFit v4.0 lines. Broad-line: a
# broad Balmer component, kept by FastSpecFit only when its model test passes (flux 0 otherwise),
# with FWHM >= 1000 km/s in Halpha, or in Hbeta where there is no broad Halpha. Seyfert: Hbeta,
# [OIII] 5007, Halpha and [NII] 6584 at flux S/N >= 3 (Kauffmann et al. 2003), above the Kewley et
# al. (2001) [NII] curve and the Seyfert-LINER line of Cid Fernandes et al. (2010).
lines = ("HBETA", "OIII_5007", "HALPHA", "NII_6584")
cols = ["TARGETID"] + [f"H{b}_BROAD_{q}" for b in ("ALPHA", "BETA") for q in ("FLUX", "SIGMA")]
cols += [f"{ln}_FLUX{q}" for ln in lines for q in ("", "_IVAR")]
d = fits.getdata(PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits", "FASTSPEC")
f = Table({c: d[c] for c in cols})
f = f[np.isin(f["TARGETID"], tid)]
fwhm = 2 * np.sqrt(2 * np.log(2))
ha_b = f["HALPHA_BROAD_FLUX"] > 0
broad = (ha_b & (fwhm * f["HALPHA_BROAD_SIGMA"] >= 1000)) | (
    ~ha_b & (f["HBETA_BROAD_FLUX"] > 0) & (fwhm * f["HBETA_BROAD_SIGMA"] >= 1000)
)
sn = np.min([f[f"{ln}_FLUX"] * np.sqrt(f[f"{ln}_FLUX_IVAR"]) for ln in lines], 0)
with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
    x = np.log10(f["NII_6584_FLUX"] / f["HALPHA_FLUX"])
    y = np.log10(f["OIII_5007_FLUX"] / f["HBETA_FLUX"])
    sey = (sn >= 3) & ((x >= 0.47) | (y > 0.61 / (x - 0.47) + 1.19)) & (y > 1.01 * x + 0.48)
tid = tid[~np.isin(tid, f["TARGETID"][broad | sey])]
print(f"No broad-line AGN ({broad.sum()}) or Seyfert ({sey.sum()}): {len(tid)}")

np.savez(OUT / "sample.npz", target_id=tid)
