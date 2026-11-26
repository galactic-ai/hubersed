"""Table of the 185 v2 outliers with their census classes, repeat states and screen flags.

As experiments/2026-11-24_outlier_census/sample.py, for the v2 flows. One row per TARGETID of the
2026-11-23 rescore with the v2 flows. A row's class before the visual tags (pre_class) is its census
class when it is in the 310 with the same branch, else its gallery92 tag, else its reviewed
2026-11-13_gallery105 class. A row with none needs a visual tag (needs_tag).
QUESTION: what are the 185 v2 outliers in the census classes, and how do they differ from the 310?
HYPOTHESIS (registered 2026-11-25, before the run): fewer emission_line outliers than the 310's 221,
a larger share of artifacts, and a group of narrow-line dwarfs from the v2 line-width prior.
INPUTS: results/2026-11-23_vac_v4_rescore/outliers_bgs_v2.npz,
results/2026-11-20_bgs_rescore/outliers_bgs_v2.npz, results/2026-11-24_outlier_census/collect.tsv,
results/2026-11-01_gallery92/<class>/, experiments/2026-11-13_gallery105/review.tsv,
results/2026-11-13_gallery105/gallery105.tsv, results/2026-11-10_data_quality_screen/{repeats.csv,
screened.npz, targets.npz, gaia5.fits, ztile.fits}, data/iron_tileqa.
SEED: none.
COMMAND: ``uv run python experiments/2026-11-25_v2_outlier_census/sample.py``.
OUTPUT: results/2026-11-25_v2_outlier_census/{sample.tsv, sample.txt}.
"""

# %%
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from hubersed.paths import PATHS

RES = PATHS["RESULTS"]
OUT = RES / Path(__file__).resolve().parent.name
DQ = RES / "2026-11-10_data_quality_screen"
CENSUS = Path(__file__).resolve().parents[1] / "2026-11-24_outlier_census" / "sample.py"
G105 = Path(__file__).resolve().parents[1] / "2026-11-13_gallery105" / "review.tsv"
RENAME = {"AGN": "agn", "fibre_2675": "fibre"}  # gallery92 tags, as the census collect.py


def gallery105():
    """Return the reviewed gallery105 class of each TARGETID."""
    rv = pd.read_csv(G105, sep="\t")
    tab = pd.read_csv(RES / "2026-11-13_gallery105" / "gallery105.tsv", sep="\t")
    tid = dict(zip(tab["nn"].astype(int), tab["target_id"].astype("int64"), strict=True))
    return {int(tid[int(n)]): c for n, c in zip(rv["nn"], rv["review_class"], strict=True)}


def load(name, path):
    """Load the file at ``path`` as module ``name``."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    """Write sample.tsv and the summary sample.txt."""
    census = load("census_sample", CENSUS)  # gallery92 tags and the 2026-11-10 screen rules
    cur = np.load(RES / "2026-11-23_vac_v4_rescore" / "outliers_bgs_v2.npz")
    full, cont = set(cur["full"].tolist()), set(cur["cont"].tolist())
    prev = np.load(RES / "2026-11-20_bgs_rescore" / "outliers_bgs_v2.npz")
    prev = set(prev["full"].tolist()) | set(prev["cont"].tolist())
    lab = census.gallery92()
    g105 = gallery105()
    star, badfib, covered = census.screen_flags()
    col = pd.read_csv(RES / "2026-11-24_outlier_census" / "collect.tsv", sep="\t")
    cen = {int(t): (b, c, k) for t, b, c, k in zip(col["target_id"], col["branch"], col["cls"],
                                                     col["kind"], strict=True)}  # fmt: skip

    rp = pd.read_csv(DQ / "repeats.csv")
    rp = rp[rp["flows"] == "new"]  # the v2 flows
    assert not rp.duplicated(["target_id", "branch"]).any()
    state = {
        (int(t), b): s for t, b, s in zip(rp["target_id"], rp["branch"], rp["state"], strict=True)
    }

    # the 2026-11-10 screen of the v2 outliers of that day must agree with the flags recomputed here
    sc = np.load(DQ / "screened.npz")
    kept = set(sc["new_full"].tolist()) | set(sc["new_cont"].tolist())
    ref = set(np.load(DQ / "targets.npz")["new"].tolist())
    dropped = ((full | cont) & ref) - kept
    assert dropped == (full | cont) & ref & (star | badfib), "screen flags differ from screened.npz"

    rows = []
    for t in sorted(full | cont):
        branch = "both" if t in full and t in cont else "full" if t in full else "cont"
        nn, cls = lab.get(t, (None, ""))
        flags = [n for n, s in (("star", star), ("fibre", badfib)) if t in s]
        cb, cc, ck = cen.get(t, ("", "", ""))
        g5 = g105.get(t, "")
        pre, src = (
            (cc, "census") if cb == branch
            else (RENAME.get(cls, cls), "gallery92") if cls
            else (g5, "gallery105") if g5
            else ("", "")
        )  # fmt: skip
        rows.append(
            {
                "target_id": t,
                "branch": branch,
                "in_310": t in cen,
                "census_branch": cb,
                "census_class": cc,
                "census_kind": ck,
                "gallery105_class": g5,
                "pre_class": pre,
                "pre_source": src,
                "needs_tag": pre == "",
                "new_since_1120": t not in prev,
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

    in310 = df["in_310"]
    need = (df["repeat_full"] == "missing") | (df["repeat_cont"] == "missing")
    same = df["census_branch"] == df["branch"]
    differ = in310 & ~same
    lines = [
        f"v2 outliers {len(df)}: full {len(full)}, cont {len(cont)}; by branch "
        f"{df['branch'].value_counts().to_dict()}",
        f"in the 310: {in310.sum()}; same branch {same.sum()}, branch differs {differ.sum()}",
        f"branch differs (v2 vs census): "
        f"{(df.loc[differ, 'branch'] + ' vs ' + df.loc[differ, 'census_branch']).value_counts().to_dict()}",
        f"not in the 310: {(~in310).sum()}: {df.loc[~in310, 'branch'].value_counts().to_dict()}",
        f"pre_class by source: {df['pre_source'].replace('', 'none').value_counts().to_dict()}",
        f"pre_class: {df.loc[df['pre_class'] != '', 'pre_class'].value_counts().to_dict()}",
        f"needs a visual tag: {df['needs_tag'].sum()}: "
        f"{df.loc[df['needs_tag'], 'branch'].value_counts().to_dict()}",
        f"new since 2026-11-20: {df['new_since_1120'].sum()}",
        f"gallery92 tagged: {(df['gallery92_class'] != '').sum()}",
        f"repeat_full: {df.loc[df['repeat_full'] != '', 'repeat_full'].value_counts().to_dict()}",
        f"repeat_cont: {df.loc[df['repeat_cont'] != '', 'repeat_cont'].value_counts().to_dict()}",
        f"need a repeat fetch {need.sum()}: {df.loc[need, 'branch'].value_counts().to_dict()}",
        f"screen_1110: {df['screen_1110'].value_counts().to_dict()}",
    ]
    text = "\n".join(lines)
    print(text)
    (OUT / "sample.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
