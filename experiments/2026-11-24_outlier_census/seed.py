"""Seed census.tsv with screen, repeat, colour, FastSpecFit and EmFit columns for each outlier.

As experiments/2026-11-13_gallery105/seed.py, on FastSpecFit v4.0 (DN4000 and FLUX_SYNTH_* sit in
its SPECPHOT HDU). Adds HdA, HgA (Worthey & Ottaviani 1997) and goto_like (Goto 2007,
arXiv:0801.1106) per DR1 coadd. The screen column is the 2026-11-10 screen (Gaia star G < 20
within 5 arcsec, fibre 2675 or 2676); for the 17 targets it did not cover it is computed here with
the same rules. Repeat states come from the 2026-11-10 table, or from repeats.py where it had none.
INPUTS: results/2026-11-24_outlier_census/{sample.tsv, gaia5_entrants.fits, repeats.csv},
results/2026-11-10_data_quality_screen/{gaia5.fits, repeats.csv}, data/iron_tileqa,
data/fastspecfit_v4.0/fastspec-iron-sv3-bright.fits,
results/2026-11-10_line_width_split/emfit_widths_sv3_bright.fits, data/datasets/desi_sv3_bright_v1.
COMMAND: ``uv run python experiments/2026-11-24_outlier_census/seed.py``.
OUTPUT: results/2026-11-24_outlier_census/census.tsv, one row per figure, in figure order.
RESULT: 2026-11-24. fs_class AGN 31, emission line 251, no strong lines 28 (all cont-only).
Screen pass 280, star 23, fibre 7; of the 17 entrants 2 are star. goto_like 1. EmFit 257 of 310.
2026-11-25: d_gr in the observed frame (FIBERFLUX x MW_TRANSMISSION, as FLUX_SYNTH); it moves by
-0.02 at the median (at most -0.06), and 29 of 310 have |d_gr| > 0.3 (28 before).
"""

import glob

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import Table, vstack

from hubersed.io.desi import DESI_WAV, load_by_targetid
from hubersed.paths import PATHS
from hubersed.sps.utils import _airtovac

RES = PATHS["RESULTS"]
OUT = RES / "2026-11-24_outlier_census"
DQ = RES / "2026-11-10_data_quality_screen"
SNMIN, BROAD_SIG, MGII_SIG, EWMIN = 5.0, 425.0, 1000.0, 3.0
# Worthey & Ottaviani (1997) Table 1: (feature, blue, red) bands in A.
BANDS = {
    "hda": ((4083.50, 4122.25), (4041.60, 4079.75), (4128.50, 4161.00)),
    "hga": ((4319.75, 4363.50), (4283.50, 4319.75), (4367.25, 4419.75)),
}
MIN_GOOD, N_MC, SEED = 0.25, 200, 0
GOTO_HD, GOTO_HA, GOTO_OII = 5.0, 3.0, 2.5
G_MAX = 20.0
BAD_FIBERS = {2675, 2676}


def lick_index(rest, flux, ivar, bands, rng):
    """Return a Lick index, its noise-draw std and the smallest good-pixel fraction of its bands."""
    vac = [(_airtovac(lo), _airtovac(hi)) for lo, hi in bands]
    sel = [(rest >= lo) & (rest <= hi) for lo, hi in vac]
    good = min((ivar[s] > 0).mean() if s.any() else 0.0 for s in sel)
    if good < MIN_GOOD:
        return np.nan, np.nan, good
    sel = [s & (ivar > 0) for s in sel]
    (f_lo, f_hi), (b_lo, b_hi), (r_lo, r_hi) = vac
    wb, wr = (b_lo + b_hi) / 2, (r_lo + r_hi) / 2
    sig = 1 / np.sqrt(np.where(ivar > 0, ivar, np.inf))

    def index(fl):
        cb, cr = (fl[s].mean() for s in sel[1:])
        cont = cb + (cr - cb) * (rest[sel[0]] - wb) / (wr - wb)
        return float((f_hi - f_lo) * (1 - np.mean(fl[sel[0]] / cont)))

    draws = [index(flux + rng.standard_normal(flux.size) * sig) for _ in range(N_MC)]
    return index(flux), float(np.std(draws)), good


def mag(f):
    """Return -2.5 log10 of a positive flux, NaN otherwise."""
    return -2.5 * np.log10(f) if f > 0 else np.nan


def gaia_star_g():
    """Return the G of the brightest Gaia star within 5 arcsec of each target that has one."""
    best = {}
    for r in vstack([Table.read(DQ / "gaia5.fits"), Table.read(OUT / "gaia5_entrants.fits")]):
        g = float(r["phot_g_mean_mag"]) if np.isfinite(r["phot_g_mean_mag"]) else 99.0
        plx, eplx = float(r["parallax"]), float(r["parallax_error"])
        pm = np.hypot(float(r["pmra"]), float(r["pmdec"]))
        stellar = (np.isfinite(plx) and np.isfinite(eplx) and eplx > 0 and plx / eplx > 5) or (
            np.isfinite(pm) and pm > 3
        )
        if stellar:
            t = int(r["tid"])
            best[t] = min(best.get(t, 99.0), g)
    return best


def bad_fibre(t, tiles):
    """Return True if target ``t`` sits on fibre 2675 or 2676 on any of its tiles."""
    for tile in tiles:
        f = sorted(glob.glob(str(PATHS["DATA"] / "iron_tileqa" / str(tile) / "tile-qa-*.fits")))
        assert f, f"no tile-qa file for tile {tile}"
        d = fits.open(f[-1])["FIBERQA"].data
        if set(np.asarray(d["FIBER"], int)[np.asarray(d["TARGETID"], np.int64) == t]) & BAD_FIBERS:
            return True
    return False


def fastspec(f, s, m, i):
    """Return the FastSpecFit line columns of row ``i``, with the gallery92 lines.py rules."""

    def sn(ln):
        iv = float(f[f"{ln}_FLUX_IVAR"][i])
        return float(f[f"{ln}_FLUX"][i]) * np.sqrt(iv) if iv > 0 else 0.0

    bha = (sn("HALPHA_BROAD"), float(f["HALPHA_BROAD_SIGMA"][i]))
    bhb = (sn("HBETA_BROAD"), float(f["HBETA_BROAD_SIGMA"][i]))
    mg = (sn("MGII_2803"), float(f["MGII_2803_SIGMA"][i]))
    broad = (bha[0] >= SNMIN and bha[1] >= BROAD_SIG) or (bhb[0] >= SNMIN and bhb[1] >= BROAD_SIG) \
        or (mg[0] >= SNMIN and mg[1] >= MGII_SIG)  # fmt: skip
    fl = {ln: float(f[f"{ln}_FLUX"][i]) for ln in ("HALPHA", "HBETA", "OIII_5007", "NII_6584")}
    ok = all(sn(ln) >= 3 and fl[ln] > 0 for ln in fl)
    n2 = (
        np.log10(fl["NII_6584"] / fl["HALPHA"])
        if fl["HALPHA"] > 0 and fl["NII_6584"] > 0
        else np.nan
    )
    o3 = (
        np.log10(fl["OIII_5007"] / fl["HBETA"])
        if fl["HBETA"] > 0 and fl["OIII_5007"] > 0
        else np.nan
    )
    bpt = ""
    if ok:
        ke = 0.61 / (n2 - 0.47) + 1.19 if n2 < 0.47 else -np.inf
        ka = 0.61 / (n2 - 0.05) + 1.30 if n2 < 0.05 else -np.inf
        bpt = "AGN" if o3 > ke else "composite" if o3 > ka else "SF"
    # HALPHA_EW_IVAR is 0 when Halpha is off the spectrum (z > 0.497); then EW and WHAN are blank.
    ewha = float(f["HALPHA_EW"][i]) if float(f["HALPHA_EW_IVAR"][i]) > 0 else np.nan
    whan = "AGN-like" if np.isfinite(n2) and n2 > -0.4 and ewha > 6 else ""
    whan = "passive or retired" if ewha < 3 else whan
    strong = any(sn(ln) >= SNMIN and float(f[f"{ln}_EW"][i]) >= EWMIN
                 for ln in ("HALPHA", "HBETA", "OIII_5007", "OII_3726"))  # fmt: skip
    cls = "AGN" if broad or bpt == "AGN" else "emission line" if strong else "no strong lines"
    # v4.0 FIBERFLUX is corrected for Milky Way extinction (fastspecfit issue 237, PR 249) and
    # FLUX_SYNTH is not, so the fibre flux goes back to the observed frame before the comparison
    fib_g = float(m["FIBERFLUX_G"][i]) * float(m["MW_TRANSMISSION_G"][i])
    fib_r = float(m["FIBERFLUX_R"][i]) * float(m["MW_TRANSMISSION_R"][i])
    d_gr = (mag(float(s["FLUX_SYNTH_G"][i])) - mag(float(s["FLUX_SYNTH_R"][i]))) - (
        mag(fib_g) - mag(fib_r)
    )
    return {
        "fs_class": cls,
        "fs_broad": broad,
        "fs_bpt": bpt,
        "fs_whan": whan,
        "fs_log_nii_ha": round(n2, 2),
        "fs_log_oiii_hb": round(o3, 2),
        "fs_ew_ha": round(ewha, 1),
        "fs_ew_oii": round(
            sum(float(f[f"OII_{w}_EW"][i]) for w in (3726, 3729))
            if any(float(f[f"OII_{w}_EW_IVAR"][i]) > 0 for w in (3726, 3729))
            else np.nan,
            1,
        ),
        "fs_dn4000": round(float(s["DN4000"][i]), 2),
        "d_gr": round(d_gr, 2),
    }


def repeats():
    """Return the repeat state and usable count of each (target, branch)."""
    old = pd.read_csv(DQ / "repeats.csv")
    old = old[old["flows"] == "old"]
    new = pd.read_csv(OUT / "repeats.csv")
    out = {}
    for tab in (old, new):
        for t, b, st, n in zip(tab["target_id"], tab["branch"], tab["state"], tab["n_usable"],
                               strict=True):  # fmt: skip
            out.setdefault((int(t), b), (st, int(n)))
    return out


def main():
    """Write the seeded table."""
    df = pd.read_csv(OUT / "sample.tsv", sep="\t", keep_default_na=False)
    names = sorted(p.stem for p in OUT.glob("*/[0-9]*_*.png"))  # in the class folders of sort.py
    assert [int(n.split("_")[1]) for n in names] == df["target_id"].tolist()
    star = gaia_star_g()
    rep = repeats()
    em = Table.read(RES / "2026-11-10_line_width_split" / "emfit_widths_sv3_bright.fits")
    erow = {int(t): i for i, t in enumerate(em["targetid"])}

    def emsig(i, c):
        sg, fl = em[f"{c}_sigma"][i], em[f"{c}_sigma_flag"][i]
        return round(float(sg), 1) if not np.ma.is_masked(sg) and fl == 0 else np.nan

    rng = np.random.default_rng(SEED)
    rows = []
    with fits.open(PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits") as h:
        f, s, m = h["FASTSPEC"].data, h["SPECPHOT"].data, h["METADATA"].data
        assert np.array_equal(f["TARGETID"], m["TARGETID"])
        assert np.array_equal(s["TARGETID"], m["TARGETID"])
        frow = {int(t): i for i, t in enumerate(m["TARGETID"])}
        for name, r in zip(names, df.itertuples(), strict=True):
            t, k = int(r.target_id), frow[int(r.target_id)]
            g = star.get(t, np.nan)
            screen = r.screen_1110
            if screen == "not covered":
                tiles = [int(x) for x in str(m["TILEID_LIST"][k]).split()]
                flags = [
                    n for n, hit in (("star", g < G_MAX), ("fibre", bad_fibre(t, tiles))) if hit
                ]
                screen = ", ".join(flags) if flags else "pass"
            brs = ("full", "cont") if r.branch == "both" else (r.branch,)
            row = {
                "nn": name.split("_")[0],
                "target_id": t,
                "z": round(float(m["Z"][k]), 4),
                "branch": r.branch,
                "v4_entrant": r.v4_entrant,
                "gallery92_class": r.gallery92_class,
                "screen": screen,
                "gaia_star_g": round(g, 2),
                "repeat_state": ";".join(f"{b}:{rep[(t, b)][0]}" for b in brs),
                "n_usable": ";".join(str(rep[(t, b)][1]) for b in brs),
            }
            row |= fastspec(f, s, m, k)
            flux, ivar, z, tid = load_by_targetid(t)
            assert tid == t, (tid, t)
            rest = DESI_WAV / (1 + float(z))
            for key, bands in BANDS.items():
                v, e, good = lick_index(rest, flux, ivar, bands, rng)
                row[key], row[f"{key}_err"], row[f"{key}_good"] = (
                    round(v, 2),
                    round(e, 2),
                    round(good, 2),
                )
            ha_used = np.isfinite(row["fs_ew_ha"])
            row["goto_like"] = bool(
                row["hda"] > GOTO_HD
                and row["fs_ew_oii"] < GOTO_OII
                and (not ha_used or row["fs_ew_ha"] < GOTO_HA)
            )
            row["goto_ha_used"] = ha_used
            i = erow.get(t)
            row |= {
                "em_ha_n_sigma": emsig(i, "ha_n") if i is not None else np.nan,
                "em_ha_b_sigma": emsig(i, "ha_b") if i is not None else np.nan,
                "em_prob_broad": round(float(em["prob_broad"][i]), 2) if i is not None else np.nan,
            }
            rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "census.tsv", sep="\t", index=False)
    print(pd.crosstab(d["fs_class"], d["branch"], margins=True).to_string())
    print(f"screen: {d['screen'].value_counts().to_dict()}")
    print(f"goto_like {d['goto_like'].sum()} (Halpha used in {d['goto_ha_used'].sum()})")
    print(f"EmFit rows {d['em_prob_broad'].notna().sum()} of {len(d)}")
    print(f"wrote {len(d)} rows to {OUT / 'census.tsv'}")


if __name__ == "__main__":
    main()
