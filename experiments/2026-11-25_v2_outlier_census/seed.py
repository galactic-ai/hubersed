"""Seed census.tsv of the 185 v2 outliers with screen, repeat, colour, FastSpecFit and EmFit columns.

As experiments/2026-11-24_outlier_census/seed.py, whose functions are reused, with the v2 repeat
states (2026-11-10 rows of the v2 flows, else repeats.py here) and one more column, ha_sig_lt32:
EmFit narrow Halpha sigma below 32 km/s, the edge under which the v2 line-width prior holds 5%
(2026-11-09_mocks_v2_outliers compare_flows.py).
INPUTS: results/2026-11-25_v2_outlier_census/{sample.tsv, gaia5_entrants.fits, repeats.csv, the
figures}, results/2026-11-10_data_quality_screen/{gaia5.fits, repeats.csv}, data/iron_tileqa,
data/fastspecfit_v4.0/fastspec-iron-sv3-bright.fits,
results/2026-11-10_line_width_split/emfit_widths_sv3_bright.fits, data/datasets/desi_sv3_bright_v1.
COMMAND: ``uv run python experiments/2026-11-25_v2_outlier_census/seed.py``.
OUTPUT: results/2026-11-25_v2_outlier_census/census.tsv, one row per figure, in figure order.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import Table

from hubersed.io.desi import DESI_WAV, load_by_targetid
from hubersed.paths import PATHS

HERE = Path(__file__).resolve().parent
RES = PATHS["RESULTS"]
OUT = RES / HERE.name
DQ = RES / "2026-11-10_data_quality_screen"
SIG_EDGE = 32.0  # km/s


def census_seed():
    """Load the census seed.py with this folder as its output folder."""
    path = HERE.parent / "2026-11-24_outlier_census" / "seed.py"
    spec = importlib.util.spec_from_file_location("census_seed", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["census_seed"] = mod
    spec.loader.exec_module(mod)
    mod.OUT = OUT  # gaia_star_g reads gaia5_entrants.fits from here
    return mod


def repeats():
    """Return the repeat state and usable count of each (target, branch) under the v2 flows."""
    old = pd.read_csv(DQ / "repeats.csv")
    old = old[old["flows"] == "new"]
    new = pd.read_csv(OUT / "repeats.csv")
    out = {}
    for tab in (old, new):
        for t, b, st, n in zip(tab["target_id"], tab["branch"], tab["state"], tab["n_usable"],
                               strict=True):  # fmt: skip
            out.setdefault((int(t), b), (st, int(n)))
    return out


def main():
    """Write the seeded table."""
    cs = census_seed()
    df = pd.read_csv(OUT / "sample.tsv", sep="\t", keep_default_na=False)
    names = sorted({p.stem for p in OUT.glob("[0-9]*_*.png")} |
                   {p.stem for p in OUT.glob("*/[0-9]*_*.png")})  # fmt: skip
    assert [int(n.split("_")[1]) for n in names] == df["target_id"].tolist()
    star = cs.gaia_star_g()
    rep = repeats()
    em = Table.read(RES / "2026-11-10_line_width_split" / "emfit_widths_sv3_bright.fits")
    erow = {int(t): i for i, t in enumerate(em["targetid"])}

    def emsig(i, c):
        sg, fl = em[f"{c}_sigma"][i], em[f"{c}_sigma_flag"][i]
        return round(float(sg), 1) if not np.ma.is_masked(sg) and fl == 0 else np.nan

    rng = np.random.default_rng(cs.SEED)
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
                flags = [n for n, hit in (("star", g < cs.G_MAX), ("fibre", cs.bad_fibre(t, tiles)))
                         if hit]  # fmt: skip
                screen = ", ".join(flags) if flags else "pass"
            brs = ("full", "cont") if r.branch == "both" else (r.branch,)
            row = {
                "nn": name.split("_")[0],
                "target_id": t,
                "z": round(float(m["Z"][k]), 4),
                "branch": r.branch,
                "in_310": r.in_310,
                "census_branch": r.census_branch,
                "census_class": r.census_class,
                "gallery105_class": r.gallery105_class,
                "pre_class": r.pre_class,
                "pre_source": r.pre_source,
                "needs_tag": r.needs_tag,
                "new_since_1120": r.new_since_1120,
                "gallery92_class": r.gallery92_class,
                "screen": screen,
                "gaia_star_g": round(g, 2),
                "repeat_state": ";".join(f"{b}:{rep[(t, b)][0]}" for b in brs),
                "n_usable": ";".join(str(rep[(t, b)][1]) for b in brs),
            }
            row |= cs.fastspec(f, s, m, k)
            flux, ivar, z, tid = load_by_targetid(t)
            assert tid == t, (tid, t)
            rest = DESI_WAV / (1 + float(z))
            for key, bands in cs.BANDS.items():
                v, e, good = cs.lick_index(rest, flux, ivar, bands, rng)
                row[key], row[f"{key}_err"], row[f"{key}_good"] = (
                    round(v, 2),
                    round(e, 2),
                    round(good, 2),
                )
            ha_used = np.isfinite(row["fs_ew_ha"])
            row["goto_like"] = bool(
                row["hda"] > cs.GOTO_HD
                and row["fs_ew_oii"] < cs.GOTO_OII
                and (not ha_used or row["fs_ew_ha"] < cs.GOTO_HA)
            )
            row["goto_ha_used"] = ha_used
            i = erow.get(t)
            row |= {
                "em_ha_n_sigma": emsig(i, "ha_n") if i is not None else np.nan,
                "em_ha_b_sigma": emsig(i, "ha_b") if i is not None else np.nan,
                "em_prob_broad": round(float(em["prob_broad"][i]), 2) if i is not None else np.nan,
            }
            row["ha_sig_lt32"] = bool(row["em_ha_n_sigma"] < SIG_EDGE)
            rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "census.tsv", sep="\t", index=False)
    print(pd.crosstab(d["fs_class"], d["branch"], margins=True).to_string())
    print(f"screen: {d['screen'].value_counts().to_dict()}")
    print(f"goto_like {d['goto_like'].sum()} (Halpha used in {d['goto_ha_used'].sum()})")
    print(f"EmFit rows {d['em_prob_broad'].notna().sum()} of {len(d)}; "
          f"ha_sig_lt32 {d['ha_sig_lt32'].sum()}")  # fmt: skip
    print(f"wrote {len(d)} rows to {OUT / 'census.tsv'}")


if __name__ == "__main__":
    main()
