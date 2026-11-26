"""Merge the census classes into the measured table and cross-check them with the measured columns.

QUESTION: how do the classes of the 310 compare with the FastSpecFit line class, the screen, the
repeat state, the colour offset d_gr and the Goto-like flag? The tag class is the gallery92 tag,
else the visual tag; the final class is the review.tsv class where one is given, else the tag.
HYPOTHESIS: none registered.
INPUTS: results/2026-11-24_outlier_census/census.tsv (seed.py), visual_labels.txt, review.tsv.
SEED: none.
COMMAND: ``uv run python experiments/2026-11-24_outlier_census/collect.py``.
RESULT: 2026-11-24. Final classes: emission_line 221, agn 29, star 17, bad_data 15, bad_sky 13,
fibre 6, composite 5, quiescent 3, transient 1. 51 artifacts (cont-only 44, full-only 6, both 1),
259 physical. Review changed 8 of 15 tags. The EmFit prob_broad >= 80 test also catches second
components below the 425 km/s cut.
Assumptions: gallery92 tags as given unless reviewed; FastSpecFit v4.0 rules of seed.py; the sky
tests behind the review are the 2026-10-31 ones on the older pickled spectra.
FIGURES: none (collect.tsv and collect.txt in results/2026-11-24_outlier_census/).
"""

import re
from pathlib import Path

import pandas as pd

from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-11-24_outlier_census"
LABELS = Path(__file__).with_name("visual_labels.txt")
REVIEW = Path(__file__).with_name("review.tsv")
ARTIFACT = ("bad_data", "bad_sky", "star", "fibre")
PHYSICAL = ("agn", "composite", "emission_line", "psb", "quiescent", "transient")
RENAME = {"AGN": "agn", "fibre_2675": "fibre"}
VISUAL = {c.replace("_", " "): c for c in ARTIFACT + PHYSICAL} | {"em line": "emission_line"}
D_GR_MAX = 0.3
SHOW = ["nn", "branch", "cls", "source", "z", "screen", "repeat_state", "fs_class", "fs_broad",
        "fs_bpt", "fs_whan", "fs_ew_ha", "d_gr", "hda", "em_prob_broad"]  # fmt: skip


def main():
    """Write collect.tsv and the cross-check tables."""
    d = pd.read_csv(OUT / "census.tsv", sep="\t", keep_default_na=False, na_values=[""],
                    dtype={"nn": str, "gallery92_class": str})  # fmt: skip
    d["gallery92_class"] = d["gallery92_class"].fillna("")
    vis = {}
    for line in LABELS.read_text().splitlines():
        m = re.fullmatch(r"(\d{3})\.\s*(.*?)\s*", line)
        vis[m[1]] = m[2]
    d["visual_tag"] = [vis.get(nn, "") for nn in d["nn"]]
    d["tag_class"] = [
        RENAME.get(g, g) if g else VISUAL[v.lower()]
        for g, v in zip(d["gallery92_class"], d["visual_tag"], strict=True)
    ]
    d["source"] = ["gallery92" if g else "visual" for g in d["gallery92_class"]]
    rv = pd.read_csv(REVIEW, sep="\t", dtype={"nn": str}).set_index("nn")
    assert (rv["prior_class"] == d.set_index("nn").loc[rv.index, "tag_class"]).all()
    d["cls"] = [rv["review_class"].get(n, c) for n, c in zip(d["nn"], d["tag_class"], strict=True)]
    d["review_sure"] = [bool(rv["review_sure"].get(n, True)) for n in d["nn"]]
    d["review_note"] = [rv["review_note"].get(n, "") for n in d["nn"]]
    d["kind"] = ["artifact" if c in ARTIFACT else "physical" for c in d["cls"]]
    assert set(d["cls"]) <= set(ARTIFACT + PHYSICAL) and len(d) == 310
    d.to_csv(OUT / "collect.tsv", sep="\t", index=False)

    lp = pd.to_numeric(d["em_prob_broad"], errors="coerce")
    agn_sig = (d["fs_class"] == "AGN") | d["fs_broad"] | d["fs_bpt"].isin(["AGN", "composite"])
    agn_sig |= (d["fs_whan"] == "AGN-like") | (lp >= 80)
    star_screen = d["screen"].str.contains("star")
    sections = [
        ("class x branch", pd.crosstab(d["cls"], d["branch"], margins=True)),
        ("kind x branch", pd.crosstab(d["kind"], d["branch"], margins=True)),
        ("class x source", pd.crosstab(d["cls"], d["source"], margins=True)),
        ("class x FastSpecFit class", pd.crosstab(d["cls"], d["fs_class"], margins=True)),
        ("class x screen", pd.crosstab(d["cls"], d["screen"], margins=True)),
        ("class x repeat state", pd.crosstab(d["cls"], d["repeat_state"], margins=True)),
        ("class x v4.0 entrant", pd.crosstab(d["cls"], d["v4_entrant"], margins=True)),
        ("emission_line with an AGN signal (FastSpecFit AGN or broad, BPT AGN or composite, WHAN "
         "AGN-like, or EmFit prob_broad >= 80)", d[(d["cls"] == "emission_line") & agn_sig][SHOW]),
        ("agn with no AGN signal", d[(d["cls"] == "agn") & ~agn_sig][SHOW]),
        ("screen star, class not star", d[star_screen & (d["cls"] != "star")][SHOW]),
        ("class star, no screen star", d[~star_screen & (d["cls"] == "star")][SHOW]),
        ("physical class, repeat cleared", d[(d["kind"] == "physical")
                                             & d["repeat_state"].str.contains("cleared")][SHOW]),
        (f"physical class, |d_gr| > {D_GR_MAX}", d[(d["kind"] == "physical")
                                                   & (d["d_gr"].abs() > D_GR_MAX)][SHOW]),
        ("goto_like or HdA - 2 err > 5, not psb", d[(d["goto_like"] | (d["hda"] - 2 * d["hda_err"] > 5))
                                                    & (d["cls"] != "psb")][SHOW]),
    ]  # fmt: skip
    lines = []
    for k, (title, tab) in enumerate(sections):
        crosstab = k < 7
        head = f"## {title}" if crosstab else f"## {title} ({len(tab)})"
        lines += [head, tab.to_string(index=crosstab), ""]
    text = "\n".join(lines)
    (OUT / "collect.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
