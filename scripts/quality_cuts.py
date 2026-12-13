"""Cut the scored DESI sample (S/N > 3) to the scope of the outlier test.

The cuts are those of the paper's sample section, applied to DESI only; the mocks stay wide by
design. It reads the latents of experiments/2026-12-12_factorized_outlier_flows, queries Gaia DR4,
and writes gaia_dr4.fits and sample.npz to that experiment's results folder.
COMMAND: ``uv run python scripts/quality_cuts.py``.
"""

import time

import numpy as np
from astropy.io import fits
from astropy.table import Table, vstack
from astroquery.gaia import Gaia
from desitarget.sv3.sv3_targetmask import bgs_mask
from scipy.stats import chi2

from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-12-12_factorized_outlier_flows"
VAC = PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits"
GAIA_COLS = (
    "parallax, parallax_error, pmra, pmra_error, pmdec, pmdec_error, parallax_pmra_corr, "
    "parallax_pmdec_corr, pmra_pmdec_corr, tentative_parallax_bias, astrometric_gof_al"
)


def bgs_parent(c):
    """Return the SV3 BGS Bright and Faint parent mask of the DR1 redshift catalog rows.

    The cuts are those of experiments/2026-11-20_bgs_parent_selection: fibre status, ZWARN,
    SPECTYPE GALAXY, and the redshift success and range of Hahn et al. (2023, arXiv:2208.08512).
    """
    z = c["Z"]
    return (
        (c["COADD_FIBERSTATUS"] == 0)
        & (c["SV3_DESI_TARGET"] != 0)
        & (c["ZWARN"] == 0)
        & (np.char.strip(np.asarray(c["SPECTYPE"]).astype(str)) == "GALAXY")
        & (z < 0.8)
        & ((c["SV3_BGS_TARGET"] & (bgs_mask["BGS_BRIGHT"] | bgs_mask["BGS_FAINT"])) != 0)
        & (c["ZERR"] < 0.0005 * (1 + z))
        & (c["DELTACHI2"] > 40)
        & (z > 0)
        & (z < 0.6)
    )


def gaia_xmatch(ra, dec):
    """Return every Gaia DR4 source within the DESI fibre radius, 0.75 arcsec (Myers et al. 2023).

    Only a row number k and a position are uploaded. The Gaia position goes in the circle, so the
    archive can use its index. Jobs are async, since astroquery caps sync jobs at 2000 rows.
    """
    query = (
        f"SELECT up.k, {', '.join('g.' + c for c in GAIA_COLS.split(', '))} FROM tap_upload.up AS up "
        "JOIN gaiadr4.gaia_source AS g ON 1 = CONTAINS(POINT(up.ra, up.dec), "
        f"CIRCLE(g.ra, g.dec, {0.75 / 3600}))"
    )
    pos = Table({"k": np.arange(len(ra)), "ra": ra, "dec": dec})
    parts = []
    for i in range(0, len(pos), 5000):
        job = Gaia.launch_job_async(
            query, upload_resource=pos[i : i + 5000], upload_table_name="up"
        )
        parts.append(job.get_results())
        time.sleep(5)
    return vstack(parts)


def gaia_moving(g):
    """Return the TARGETIDs with a Gaia DR4 source in the fibre that moves.

    T is the chi2 of (parallax - tentative_parallax_bias, pmra, pmdec) against zero with the Gaia
    covariance, and each target keeps its largest T. Galaxies are wider than chi2(3): good fits
    (astrometric_gof_al <= 3, Gaia DR4 data model) take chi2(3) scaled to their median, the rest
    their own quantile. The false-rejection rate is 1e-4. A null bias takes the CRF4 median,
    -0.046 mas (Hernandez et al.).
    """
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
        good,
        np.median(T[good]) / chi2.median(3) * chi2.isf(1e-4, 3),
        np.quantile(T[~good], 1 - 1e-4),
    )
    return g["TARGETID"][T > cut], len(g)


def agn(f):
    """Return the broad-line AGN and Seyfert masks from FastSpecFit v4.0 line columns.

    Broad-line: a broad Balmer component, kept by FastSpecFit only when its model test passes (flux
    0 otherwise), with FWHM >= 1000 km/s in Halpha, or in Hbeta where there is no broad Halpha.
    Seyfert: Hbeta, [OIII] 5007, Halpha and [NII] 6584 at flux S/N >= 3 (Kauffmann et al. 2003),
    above the Kewley et al. (2001) [NII] curve and the Seyfert-LINER line of Cid Fernandes et al.
    (2010).
    """
    fwhm = 2 * np.sqrt(2 * np.log(2))
    ha_b = f["HALPHA_BROAD_FLUX"] > 0
    broad = (ha_b & (fwhm * f["HALPHA_BROAD_SIGMA"] >= 1000)) | (
        ~ha_b & (f["HBETA_BROAD_FLUX"] > 0) & (fwhm * f["HBETA_BROAD_SIGMA"] >= 1000)
    )
    lines = ("HBETA", "OIII_5007", "HALPHA", "NII_6584")
    sn = np.min([f[f"{ln}_FLUX"] * np.sqrt(f[f"{ln}_FLUX_IVAR"]) for ln in lines], 0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        x = np.log10(f["NII_6584_FLUX"] / f["HALPHA_FLUX"])
        y = np.log10(f["OIII_5007_FLUX"] / f["HBETA_FLUX"])
        sey = (sn >= 3) & ((x >= 0.47) | (y > 0.61 / (x - 0.47) + 1.19)) & (y > 1.01 * x + 0.48)
    return broad, sey


def main():
    """Apply the cuts in order, print the number left after each, and write sample.npz."""
    tid = np.load(OUT / "latents.npz")["desi_tid"]
    print(f"S/N > 3: {len(tid)}")
    with fits.open(PATHS["DATA"] / "desi_dr1" / "zpix-sv3-bright.fits", memmap=True) as h:
        d = Table(h["ZCATALOG"].data[np.isin(h["ZCATALOG"].data["TARGETID"], tid)])
    assert np.unique(d["TARGETID"]).size == len(d)
    tid = tid[np.isin(tid, d["TARGETID"][bgs_parent(d)])]
    print(f"BGS parent: {len(tid)}")

    vac = Table.read(VAC, hdu="METADATA")
    tid = tid[np.isin(tid, vac["TARGETID"])]
    print(f"Cut 1, FastSpecFit v4.0 row: {len(tid)}")
    z = dict(zip(vac["TARGETID"], vac["Z"], strict=True))
    tid = tid[[0.01 <= z[t] <= 0.6 for t in tid]]
    print(f"Cut 2, VAC z in 0.01-0.6 (the mocks' range): {len(tid)}")

    p = d[np.isin(d["TARGETID"], tid)]
    g = gaia_xmatch(p["TARGET_RA"], p["TARGET_DEC"])
    g["TARGETID"] = p["TARGETID"][g["k"]]
    g.remove_column("k")
    g.write(OUT / "gaia_dr4.fits", overwrite=True)
    # Read back so that null Gaia values arrive as NaN rather than masked.
    moving, n = gaia_moving(Table.read(OUT / "gaia_dr4.fits", mask_invalid=False))
    tid = tid[~np.isin(tid, moving)]
    print(f"Cut 3, Gaia DR4 in-fibre motion ({n} tested): {len(tid)}")

    cols = ["TARGETID"] + [f"H{b}_BROAD_{q}" for b in ("ALPHA", "BETA") for q in ("FLUX", "SIGMA")]
    cols += [
        f"{ln}_FLUX{q}"
        for ln in ("HBETA", "OIII_5007", "HALPHA", "NII_6584")
        for q in ("", "_IVAR")
    ]
    f = fits.getdata(VAC, "FASTSPEC")
    f = Table({c: f[c] for c in cols})
    f = f[np.isin(f["TARGETID"], tid)]
    broad, sey = agn(f)
    tid = tid[~np.isin(tid, f["TARGETID"][broad | sey])]
    print(f"Cut 4, no broad-line AGN ({broad.sum()}) or Seyfert ({sey.sum()}): {len(tid)}")
    np.savez(OUT / "sample.npz", target_id=tid)


if __name__ == "__main__":
    main()
