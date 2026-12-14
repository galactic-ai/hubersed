"""Blind visual tags of the figures against the rule classes of rules.py.

Tags come from the figures alone (tag_instructions.txt). Source census: the 2026-11-24 census
class; new: tagged here.
QUESTION: how often does the visual tag agree with the rule class, and which tags fit no class?
HYPOTHESIS: none registered.
INPUTS: visual_tags.tsv here, figures.tsv and rules.tsv of this experiment.
SEED: none.
COMMAND: ``uv run python experiments/2026-12-13_both_pairs_census/compare.py``.
RESULT: pending.
FIGURES: none (compare.txt).
"""

from pathlib import Path

import pandas as pd

from hubersed.paths import PATHS

HERE = Path(__file__).resolve().parent
OUT = PATHS["RESULTS"] / HERE.name

tags = pd.read_csv(HERE / "visual_tags.tsv", sep="\t", dtype={"nn": str}, keep_default_na=False)
fig = pd.read_csv(OUT / "figures.tsv", sep="\t", dtype={"nn": str})
rules = pd.read_csv(OUT / "rules.tsv", sep="\t", usecols=["target_id", "rule_class"])
d = fig.merge(tags, on=["nn", "target_id"], validate="1:1").merge(rules, on="target_id")
assert len(d) == len(fig) == len(tags)
text = []
for name, x in [("all", d), *d.groupby("source")]:
    placed = x[x["rule_class"] != "unplaced"]
    text += [
        f"## {name} {len(x)}: {x['tag'].value_counts().to_dict()}",
        f"## {name}, tag differs from rule class: {(placed['tag'] != placed['rule_class']).sum()}"
        f" of {len(placed)} placed",
    ]
text += [
    "", f"## tag (rows) x rule class, all {len(d)} figures",
    pd.crosstab(d["tag"], d["rule_class"], margins=True).to_string(), "", "## new: tags",
    d.loc[d["tag"] == "new", ["nn", "target_id", "source", "rule_class", "note"]]
    .sort_values(["source", "note"]).to_string(index=False),
]  # fmt: skip
(OUT / "compare.txt").write_text("\n".join(text) + "\n")
print("\n".join(text))
