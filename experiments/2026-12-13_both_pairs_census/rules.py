"""Census classes from the measured columns, checked on the 287 outliers the census already sorted.

Rules apply in order, first match wins. Each comes from the 2026-11-24 collect.txt cross-checks:
screen fibre -> fibre (6 of 6 fibre), screen star -> star (16 of 17), FastSpecFit AGN -> agn (23 of
29), BPT composite and WHAN AGN-like -> composite (5 of 5), FastSpecFit emission line ->
emission_line (220 of 221). FastSpecFit no strong lines stays unplaced: quiescent, bad_sky and
bad_data share it and no column separates them. No QAFIBERSTATUS rule: a set bit is no more common
in bad_data than in emission_line (rules.txt).
QUESTION: which census class does each outlier fall in by the measured columns?
HYPOTHESIS: none registered.
INPUTS: census.tsv here (seed.py).
SEED: none.
COMMAND: ``uv run python experiments/2026-12-13_both_pairs_census/rules.py``.
RESULT: 2026-12-13. Agreement on the 287: emission_line 218/220, star 16/17, fibre 6/6,
composite 3/3, agn 3/9, bad_data 0/15, bad_sky 0/13, quiescent 0/3, transient 0/1. All 3,899:
emission_line 3,285, unplaced 345, star 132, composite 76, agn 44, fibre 17.
Assumptions: rules set on the 310 census outliers, so the 287 check is in-sample; FastSpecFit v4.0.
FIGURES: none (rules.tsv and rules.txt).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / Path(__file__).resolve().parent.name

d = pd.read_csv(OUT / "census.tsv", sep="\t", keep_default_na=False, na_values=["", "nan"])
d[["census_class", "fs_bpt", "fs_whan"]] = d[["census_class", "fs_bpt", "fs_whan"]].fillna("")
rules = [
    ("fibre", d["screen"].str.contains("fibre")),
    ("star", d["screen"].str.contains("star")),
    ("agn", d["fs_class"] == "AGN"),
    ("composite", (d["fs_bpt"] == "composite") & (d["fs_whan"] == "AGN-like")),
    ("emission_line", d["fs_class"] == "emission line"),
]
d["rule_class"] = np.select([m for _, m in rules], [c for c, _ in rules], "unplaced")
d.to_csv(OUT / "rules.tsv", sep="\t", index=False)

k = d[d["census_class"] != ""]
tab = pd.crosstab(k["census_class"], k["rule_class"], margins=True)
agree = [f"{c}: {(k['rule_class'][k['census_class'] == c] == c).sum()}/{n}"
         for c, n in k["census_class"].value_counts().items()]  # fmt: skip
final = np.where(d["census_class"] != "", d["census_class"], d["rule_class"])
text = "\n".join([
    f"## census class (rows) x rule class, the {len(k)} in the census", tab.to_string(), "",
    "## agreement per census class: " + ", ".join(agree), "",
    f"## rule class, all {len(d)}: {d['rule_class'].value_counts().to_dict()}",
    f"## rule class, the {len(d) - len(k)} new: "
    f"{d.loc[d['census_class'] == '', 'rule_class'].value_counts().to_dict()}",
    f"## final class (census, else rule), all {len(d)}: "
    f"{pd.Series(final).value_counts().to_dict()}", "",
    "## census class x any tile-QA QAFIBERSTATUS bit set",
    pd.crosstab(k["census_class"], k["qa_bits"] > 0).to_string(),
])  # fmt: skip
(OUT / "rules.txt").write_text(text + "\n")
print(text)
