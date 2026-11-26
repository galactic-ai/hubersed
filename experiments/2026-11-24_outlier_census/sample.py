"""Table of the 310 baseline outliers with their earlier tags, repeat states and screen flags.

One row per TARGETID of the 2026-11-23 rescore. The columns are the branch, whether the galaxy
entered with FastSpecFit v4.0, its gallery92 number and class, its repeat state per branch from the
2026-11-10 repeat table, and the 2026-11-10 screen flag (Gaia star G < 20 within 5 arcsec, fibre
2675 or 2676), recomputed with that screen's rules.
INPUTS: results/2026-11-23_vac_v4_rescore/outliers_bgs.npz, results/outliers310_sample.npz,
results/2026-11-01_gallery92/<class>/, results/2026-11-10_data_quality_screen/{repeats.csv,
screened.npz, targets.npz, gaia5.fits, ztile.fits}, data/iron_tileqa.
COMMAND: ``uv run python experiments/2026-11-24_outlier_census/sample.py``.
OUTPUT: results/2026-11-24_outlier_census/{sample.tsv, sample.txt}.
RESULT: 2026-11-24. 310 outliers (full-only 219, cont-only 78, both 13), 17 of them v4.0
entrants. 85 have gallery92 tags (cont-only 75, both 10), 225 have none. 45 have no repeat row.
The screen flags 28 (star 21, fibre 7) and did not cover the 17 entrants.
Assumptions: repeat states and screen flags from the 2026-11-10 inputs, same baseline flows.
"""

import glob
import re

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import Table

from hubersed.paths import PATHS

RES = PATHS["RESULTS"]
OUT = RES / "2026-11-24_outlier_census"
DQ = RES / "2026-11-10_data_quality_screen"
G_MAX = 20.0
BAD_FIBERS = {2675, 2676}


def gallery92():
    """Return the gallery92 number and class of each sorted TARGETID."""
    lab = {}
    for p in (RES / "2026-11-01_gallery92").glob("*/*.png"):
        m = re.fullmatch(r"(\d+)_(\d+)\.png", p.name)
        if m and p.parent.name != "cutouts":
            lab[int(m[2])] = (int(m[1]), p.parent.name)
    return lab


def screen_flags():
    """Return the Gaia star and bad fibre TARGETIDs of the 2026-11-10 screen, and its targets."""
    star = set()
    for r in Table.read(DQ / "gaia5.fits"):
        g = float(r["phot_g_mean_mag"]) if np.isfinite(r["phot_g_mean_mag"]) else 99.0
        plx, eplx = float(r["parallax"]), float(r["parallax_error"])
        pm = np.hypot(float(r["pmra"]), float(r["pmdec"]))
        stellar = (np.isfinite(plx) and np.isfinite(eplx) and eplx > 0 and plx / eplx > 5) or (
            np.isfinite(pm) and pm > 3
        )
        if stellar and g < G_MAX:
            star.add(int(r["tid"]))
    fiber = {}
    for tile in np.unique(np.asarray(Table.read(DQ / "ztile.fits")["tileid"], int)):
        f = sorted(glob.glob(str(PATHS["DATA"] / "iron_tileqa" / str(tile) / "tile-qa-*.fits")))
        d = fits.open(f[-1])["FIBERQA"].data
        for t, fb in zip(
            np.asarray(d["TARGETID"], np.int64), np.asarray(d["FIBER"], int), strict=True
        ):
            fiber.setdefault(int(t), set()).add(int(fb))
    badfib = {t for t, fbs in fiber.items() if fbs & BAD_FIBERS}
    tg = np.load(DQ / "targets.npz")
    covered = set(np.concatenate([tg["old"], tg["new"], tg["control"]]).tolist())
    return star & covered, badfib & covered, covered


def main():
    """Write sample.tsv and the summary sample.txt."""
    cur = np.load(RES / "2026-11-23_vac_v4_rescore" / "outliers_bgs.npz")
    full, cont = set(cur["full"].tolist()), set(cur["cont"].tolist())
    old310 = set(np.load(RES / "outliers310_sample.npz")["target_ids"].tolist())
    lab = gallery92()
    star, badfib, covered = screen_flags()

    rp = pd.read_csv(DQ / "repeats.csv")
    rp = rp[rp["flows"] == "old"]
    assert not rp.duplicated(["target_id", "branch"]).any()
    state = {
        (int(t), b): s for t, b, s in zip(rp["target_id"], rp["branch"], rp["state"], strict=True)
    }

    sc = np.load(DQ / "screened.npz")
    kept = set(sc["old_full"].tolist()) | set(sc["old_cont"].tolist())
    dropped = ((full | cont) & old310) - kept
    assert dropped == (full | cont) & old310 & (star | badfib), (
        "screen flags differ from screened.npz"
    )

    rows = []
    for t in sorted(full | cont):
        branch = "both" if t in full and t in cont else "full" if t in full else "cont"
        nn, cls = lab.get(t, (None, ""))
        flags = [n for n, s in (("star", star), ("fibre", badfib)) if t in s]
        rows.append(
            {
                "target_id": t,
                "branch": branch,
                "v4_entrant": t not in old310,
                "gallery92_nn": nn,
                "gallery92_class": cls,
                "repeat_full": state.get((t, "full"), "missing") if t in full else "",
                "repeat_cont": state.get((t, "cont"), "missing") if t in cont else "",
                "screen_1110": ", ".join(flags)
                if flags
                else "pass"
                if t in covered
                else "not covered",
            }
        )
    df = pd.DataFrame(rows).astype({"gallery92_nn": "Int64"})
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "sample.tsv", sep="\t", index=False)

    tagged = df["gallery92_class"] != ""
    need = (df["repeat_full"] == "missing") | (df["repeat_cont"] == "missing")
    lines = [
        f"outliers {len(df)}: full {len(full)}, cont {len(cont)}; by branch "
        f"{df['branch'].value_counts().to_dict()}",
        f"v4.0 entrants {df['v4_entrant'].sum()}: {df.loc[df['v4_entrant'], 'branch'].value_counts().to_dict()}",
        f"gallery92 tagged {tagged.sum()}: {df.loc[tagged, 'branch'].value_counts().to_dict()}",
        f"untagged {(~tagged).sum()}: {df.loc[~tagged, 'branch'].value_counts().to_dict()}",
        f"gallery92 classes: {df.loc[tagged, 'gallery92_class'].value_counts().to_dict()}",
        f"repeat_full: {df.loc[df['repeat_full'] != '', 'repeat_full'].value_counts().to_dict()}",
        f"repeat_cont: {df.loc[df['repeat_cont'] != '', 'repeat_cont'].value_counts().to_dict()}",
        f"need a repeat fetch {need.sum()}: {df.loc[need, 'branch'].value_counts().to_dict()}",
        f"screen_1110: {df['screen_1110'].value_counts().to_dict()}",
        f"screen drops by branch: {df.loc[df['screen_1110'].isin(['star', 'fibre', 'star, fibre']), 'branch'].value_counts().to_dict()}",
    ]
    text = "\n".join(lines)
    print(text)
    (OUT / "sample.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
