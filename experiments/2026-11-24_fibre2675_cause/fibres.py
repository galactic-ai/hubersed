"""Outlier rate, log p and fibre-status bits per fibre for the scored sample, around fibre 2675.

One row per sv3/bright tile on which a scored galaxy sits (tile-QA FIBERQA). Log p and flags come
from the baseline flows behind the 310. Bit names are the fibermask of desispec 0.56.2, the Iron
version (py/desispec/maskbits.py).
INPUTS: data/iron_tiles/tiles-iron.csv, data/iron_tileqa/<tile>/tile-qa-*.fits,
results/2026-11-23_vac_v4_screen/v4.0/scored_bgs.npz,
results/noised_cue_meanzero_wide_flow/desi_outliers_flow_nsf_<tag>latent_snr3.pt.
COMMAND: ``uv run python experiments/2026-11-24_fibre2675_cause/fibres.py``.
OUTPUT: results/2026-11-24_fibre2675_cause/{fibres.npz, fibres.txt}.
RESULT: 2026-11-24. 213,359 tile rows on 105,124 galaxies. Fibre 2675 has 5 cont outliers in 43
rows (0.116 against 0.0010, binomial P 1.0e-9 before trials over about 4,500 fibres), median cont10
log p -7.84 against -4.70; 2676 has 2 in 44 (P 9.6e-4). BADAMPZ is set on every row of petal 5
fibres 2664-2674 and on 0.06% of other rows; 2675 and 2676 are not flagged. 2663 is normal.
Assumptions: baseline flows; galaxies new in the v4.0 sample (215) have no log p and are left out.
"""

import csv
import glob

import numpy as np
import torch
from astropy.io import fits
from scipy.stats import binom

from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-11-24_fibre2675_cause"
FLOWS = PATHS["RESULTS"] / "noised_cue_meanzero_wide_flow"
TAGS = {"full": ("6", "10", "15"), "cont": ("cont10", "cont15")}
NEAR = range(2660, 2681)
BITS = {0: "UNASSIGNED", 1: "STUCKPOSITIONER", 2: "BROKENFIBER", 3: "RESTRICTED",
        8: "MISSINGPOSITION", 9: "BADPOSITION", 10: "POORPOSITION", 12: "LOWTRANSMISSION",
        15: "LOWEFFTIME", 16: "BADFIBER", 17: "BADTRACE", 18: "BADFLAT", 19: "BADARC",
        20: "MANYBADCOL", 21: "MANYREJECTED", 22: "BADAMPB", 23: "BADAMPR", 24: "BADAMPZ",
        25: "BADPETALPOS", 26: "BADPETALSKY", 27: "BADPETALSTDSTAR", 28: "BADPETALFLUXCAL",
        29: "BADPETALSNR", 30: "BADREADNOISE"}  # fmt: skip


def tile_rows():
    """Return TARGETID, TILEID, FIBER, QAFIBERSTATUS and EFFTIME_SPEC over all sv3/bright tiles."""
    with open(PATHS["DATA"] / "iron_tiles" / "tiles-iron.csv") as f:
        tiles = [(int(r["TILEID"]), int(r["LASTNIGHT"])) for r in csv.DictReader(f)
                 if r["SURVEY"] == "sv3" and r["PROGRAM"] == "bright"]  # fmt: skip
    cols = {k: [] for k in ("tid", "tile", "fiber", "qa", "efftime")}
    for tile, night in tiles:
        (path,) = glob.glob(
            str(PATHS["DATA"] / "iron_tileqa" / str(tile) / f"tile-qa-{tile}-thru{night}.fits")
        )
        q = fits.getdata(path, "FIBERQA")
        cols["tid"].append(np.asarray(q["TARGETID"], np.int64))
        cols["tile"].append(np.full(len(q), tile))
        cols["fiber"].append(np.asarray(q["FIBER"], int))
        cols["qa"].append(np.asarray(q["QAFIBERSTATUS"], np.int64))
        cols["efftime"].append(np.asarray(q["EFFTIME_SPEC"], float))
    return {k: np.concatenate(v) for k, v in cols.items()}, len(tiles)


def flags():
    """Return sorted TARGETIDs, cont10 log p and the full and cont outlier masks of the baseline flows."""
    lp, thr = {}, {}
    for tags in TAGS.values():
        for tag in tags:
            o = torch.load(FLOWS / f"desi_outliers_flow_nsf_{tag}latent_snr3.pt", weights_only=False,
                           map_location="cpu")  # fmt: skip
            tid = np.asarray(o["desi_target_ids"], np.int64)
            k = np.argsort(tid)
            ids, lp[tag], thr[tag] = (
                tid[k],
                np.asarray(o["log_p_desi"], float)[k],
                float(o["threshold"]),
            )
    out = {b: np.all([lp[t] <= thr[t] for t in tags], axis=0) for b, tags in TAGS.items()}
    return ids, lp["cont10"], out


def main():
    """Write the per-row table and the summary."""
    OUT.mkdir(parents=True, exist_ok=True)
    rows, n_tiles = tile_rows()
    keep = np.load(PATHS["RESULTS"] / "2026-11-23_vac_v4_screen" / "v4.0" / "scored_bgs.npz")[
        "keep"
    ]
    ids, lp10, out = flags()
    sel = np.isin(rows["tid"], keep) & np.isin(rows["tid"], ids)
    rows = {k: v[sel] for k, v in rows.items()}
    pos = np.searchsorted(ids, rows["tid"])
    rows["lp_cont10"] = lp10[pos]
    rows["out_cont"], rows["out_full"] = out["cont"][pos], out["full"][pos]
    np.savez(OUT / "fibres.npz", **rows)

    f = rows["fiber"]
    p_cont = rows["out_cont"].mean()
    lines = [
        f"{n_tiles} sv3/bright tiles; {f.size} sample tile rows on {np.unique(rows['tid']).size} galaxies "
        f"({np.isin(keep, ids).sum()} of {keep.size} scored galaxies have baseline log p)",
        f"all rows: cont outlier rate {p_cont:.4f}, full {rows['out_full'].mean():.4f}, "
        f"median cont10 log p {np.median(rows['lp_cont10']):.2f}",
        "",
        "fibre  rows  cont_out  rate    binom_P   full_out  median_cont10",
    ]
    for fib in NEAR:
        m = f == fib
        k = int(rows["out_cont"][m].sum())
        p = binom.sf(k - 1, m.sum(), p_cont) if m.any() else np.nan
        lines.append(f"{fib}  {m.sum():4d}  {k:8d}  {k / max(m.sum(), 1):.3f}  {p:9.2e}  "
                     f"{int(rows['out_full'][m].sum()):8d}  {np.median(rows['lp_cont10'][m]):.2f}")  # fmt: skip
    rate = np.bincount(f, weights=rows["out_cont"].astype(float), minlength=5000)
    n = np.bincount(f, minlength=5000)
    big = n >= 10
    order = np.argsort(-(rate[big] / n[big]))
    lines += ["", "highest cont outlier rates (fibres with >= 10 rows): " + ", ".join(
        f"{fb} {int(rate[fb])}/{n[fb]}" for fb in np.flatnonzero(big)[order][:10])]  # fmt: skip
    lines += ["", "QAFIBERSTATUS bits: fraction of rows on fibres 2666-2676 vs all other rows"]
    near = (f >= 2666) & (f <= 2676)
    for b, name in BITS.items():
        on = (rows["qa"] >> b) & 1
        if on.any():
            lines.append(f"{name:16s} near {on[near].mean():.3f} ({on[near].sum()}/{near.sum()})  "
                         f"others {on[~near].mean():.4f}")  # fmt: skip
    for fib in (2666, 2675, 2676):
        m = f == fib
        qa = rows["qa"][m]
        set_bits = sorted({BITS.get(b, str(b)) for v in qa for b in range(31) if (v >> b) & 1})
        lines.append(
            f"fibre {fib}: rows with any bit {int((qa != 0).sum())}/{m.sum()}; bits {set_bits}"
        )
    badz = (rows["qa"] >> 24) & 1
    p5 = sorted({int(x) for x in f[(badz == 1) & (f >= 2500) & (f < 3000)]})
    lines += [
        "",
        f"petal 5 fibres with BADAMPZ on any row: {p5}",
        "fibre  rows  BADAMPZ  LOWEFFTIME",
    ]
    for fib in NEAR:
        m = f == fib
        if m.any():
            lo = ((rows["qa"][m] >> 15) & 1).mean()
            lines.append(f"{fib}  {m.sum():4d}  {badz[m].mean():.2f}  {lo:.2f}")
    text = "\n".join(lines)
    print(text)
    (OUT / "fibres.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
