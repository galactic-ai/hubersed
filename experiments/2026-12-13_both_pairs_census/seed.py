"""Measured columns for each outlier of sample.py, as the 2026-11-24 census seed.py, vectorised.

Screen (Gaia star G < 20 within 5 arcsec, fibre 2675 or 2676), FastSpecFit v4.0 line class, BPT and
WHAN, qa_bits (OR of tile-QA QAFIBERSTATUS over the target's tiles) and the EmFit broad probability.
INPUTS: sample.tsv and gaia5.fits here, data/iron_tileqa, data/fastspecfit_v4.0,
results/2026-11-10_line_width_split/emfit_widths_sv3_bright.fits.
COMMAND: ``uv run python experiments/2026-12-13_both_pairs_census/seed.py``.
OUTPUT: results/2026-12-13_both_pairs_census/census.tsv, one row per sample.tsv row.
"""

import glob
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / Path(__file__).resolve().parent.name
SNMIN, BROAD_SIG, MGII_SIG, EWMIN = 5.0, 425.0, 1000.0, 3.0


def fastspec(f):
    """Return the FastSpecFit columns of the census seed.py for every row of ``f``."""
    sn = {ln: np.where(f[f"{ln}_FLUX_IVAR"] > 0, f[f"{ln}_FLUX"]
                       * np.sqrt(np.clip(f[f"{ln}_FLUX_IVAR"], 0, None)), 0.0)
          for ln in ("HALPHA_BROAD", "HBETA_BROAD", "MGII_2803", "HALPHA", "HBETA", "OIII_5007",
                     "NII_6584", "OII_3726")}  # fmt: skip
    broad = (
        ((sn["HALPHA_BROAD"] >= SNMIN) & (f["HALPHA_BROAD_SIGMA"] >= BROAD_SIG))
        | ((sn["HBETA_BROAD"] >= SNMIN) & (f["HBETA_BROAD_SIGMA"] >= BROAD_SIG))
        | ((sn["MGII_2803"] >= SNMIN) & (f["MGII_2803_SIGMA"] >= MGII_SIG))
    )
    fl = {
        ln: np.asarray(f[f"{ln}_FLUX"], float)
        for ln in ("HALPHA", "HBETA", "OIII_5007", "NII_6584")
    }
    ok = np.all([(sn[ln] >= 3) & (fl[ln] > 0) for ln in fl], 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        n2 = np.where((fl["HALPHA"] > 0) & (fl["NII_6584"] > 0),
                      np.log10(fl["NII_6584"] / fl["HALPHA"]), np.nan)  # fmt: skip
        o3 = np.where((fl["HBETA"] > 0) & (fl["OIII_5007"] > 0),
                      np.log10(fl["OIII_5007"] / fl["HBETA"]), np.nan)  # fmt: skip
        ke = np.where(n2 < 0.47, 0.61 / (n2 - 0.47) + 1.19, -np.inf)
        ka = np.where(n2 < 0.05, 0.61 / (n2 - 0.05) + 1.30, -np.inf)
    bpt = np.where(~ok, "", np.where(o3 > ke, "AGN", np.where(o3 > ka, "composite", "SF")))
    # HALPHA_EW_IVAR is 0 when Halpha is off the spectrum (z > 0.497); then EW and WHAN are blank.
    ewha = np.where(f["HALPHA_EW_IVAR"] > 0, np.asarray(f["HALPHA_EW"], float), np.nan)
    whan = np.where(np.isfinite(n2) & (n2 > -0.4) & (ewha > 6), "AGN-like", "")
    whan = np.where(ewha < 3, "passive or retired", whan)
    strong = np.any([(sn[ln] >= SNMIN) & (f[f"{ln}_EW"] >= EWMIN)
                     for ln in ("HALPHA", "HBETA", "OIII_5007", "OII_3726")], 0)  # fmt: skip
    agn = broad | (bpt == "AGN")
    return Table({
        "fs_class": np.where(agn, "AGN", np.where(strong, "emission line", "no strong lines")),
        "fs_broad": broad, "fs_bpt": bpt, "fs_whan": whan,
        "fs_log_nii_ha": n2.round(2), "fs_log_oiii_hb": o3.round(2), "fs_ew_ha": ewha.round(1),
    })  # fmt: skip


d = Table.read(OUT / "sample.tsv", format="ascii.tab")["target_id", "census_class"]
tids = np.asarray(d["target_id"], np.int64)
with fits.open(PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits") as h:
    m = h["METADATA"].data
    order = np.argsort(m["TARGETID"])
    k = order[np.searchsorted(m["TARGETID"], tids, sorter=order)]
    assert np.array_equal(m["TARGETID"][k], tids)
    f, m = h["FASTSPEC"].data[k], m[k]
assert np.all(m["COADD_FIBERSTATUS"] == 0)
d["z"] = np.asarray(m["Z"], float).round(4)

# Gaia star: parallax / error > 5 or proper motion > 3 mas/yr, as the 2026-11-10 screen.
g = Table.read(OUT / "gaia5.fits")
g = {c: np.ma.filled(g[c].astype(float), np.nan) for c in g.colnames if c != "source_id"} | {
    "tid": np.asarray(g["tid"], np.int64)
}
with np.errstate(divide="ignore", invalid="ignore"):
    sel = ((g["parallax_error"] > 0) & (g["parallax"] / g["parallax_error"] > 5)) | (
        np.hypot(g["pmra"], g["pmdec"]) > 3
    )
star = {}
for t, mg in zip(g["tid"][sel], np.nan_to_num(g["phot_g_mean_mag"][sel], nan=99.0), strict=True):
    star[int(t)] = min(star.get(int(t), 99.0), float(mg))
d["gaia_star_g"] = [round(star.get(t, np.nan), 2) for t in tids]

fib, qa = {}, {}
for tile in sorted({int(x) for x in " ".join(m["TILEID_LIST"]).split()}):
    q = fits.getdata(
        sorted(glob.glob(str(PATHS["DATA"] / f"iron_tileqa/{tile}/tile-qa-*.fits")))[-1]
    )
    q = q[np.isin(q["TARGETID"], tids)]
    for t, fb, b in zip(q["TARGETID"].tolist(), q["FIBER"].tolist(), q["QAFIBERSTATUS"].tolist(),
                        strict=True):  # fmt: skip
        fib.setdefault(t, set()).add(fb)
        qa[t] = qa.get(t, 0) | b
assert set(fib) == set(tids.tolist())
hits = [(("star", star.get(t, 99) < 20), ("fibre", bool(fib[t] & {2675, 2676})))
        for t in tids.tolist()]  # fmt: skip
d["screen"] = [", ".join(n for n, hit in h if hit) or "pass" for h in hits]
d["qa_bits"] = [qa[t] for t in tids.tolist()]
d = Table([*d.columns.values(), *fastspec(f).columns.values()])

em = Table.read(PATHS["RESULTS"] / "2026-11-10_line_width_split" / "emfit_widths_sv3_bright.fits")
erow = {int(t): i for i, t in enumerate(em["targetid"])}
i = np.array([erow.get(t, -1) for t in tids.tolist()])
d["em_prob_broad"] = np.where(i >= 0, em["prob_broad"][i], np.nan).round(2)
d.write(OUT / "census.tsv", format="ascii.tab", overwrite=True)
print(f"wrote {len(d)} rows")
