"""Table of the classes of all baseline and UberSED outliers, for the paper.

QUESTION: what are the 3,916 baseline outliers and the 105 UberSED outliers?
INPUTS: classes.ecsv (rule classes), baseline_tags.tsv and review_105.tsv (tags).
COMMAND: ``uv run python experiments/2026-12-23_outlier_analysis/census_table.py``.
RESULT: baseline 2,824 star-forming (72.1%), 644 quiescent (16.4%), 274 reduction issue (7.0%), 65
    composite, 46 AGN. UberSED 43 star-forming (41.0%), 27 reduction issue (25.7%), 6 AGN.
Assumptions: a tag replaces the rule class. 2,378 line-cut baseline outliers have no tag and keep the
    rule. All spectra were looked at once, most on small panels. Star-forming means Halpha EW of 3 A
    or more and no AGN sign, quiescent less than 3 A. 99 outliers are in both columns. Reduction
    issue means a visible fault, or a blue end that is wrong against a DR1 repeat
    (reduction_checks.py). A blue end that is only raised and has no repeat keeps its galaxy class.
    Four of the wrong redshifts come from a meteor line.
Tables census_table.ecsv and census_table.tex.
"""

from collections import Counter

from astropy.table import Table

from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-12-23_outlier_analysis"
LABELS = {
    "Star-forming": ["emission_line"],
    "Quiescent": ["early_type"],
    "Composite": ["composite"],
    "AGN": ["agn"],
    "LINER": ["liner"],
    "Dusty spiral": ["dusty_spiral"],
    "Post-starburst": ["psb"],
    "Supernova or TDE": ["supernova"],
    "Two objects in the fibre": ["blend"],
    "Star": ["star"],
    "Wrong redshift": ["wrong_z"],
    "Reduction issue": ["data"],
}
NOTE = "Dusty spirals were not searched for among the 2,378 baseline outliers that keep the rule class."
RULE = {"star-forming": "emission_line", "weak or no lines": "early_type"}

classes = Table.read(OUT / "classes.ecsv")
tags = {}
for name in ("baseline_tags.tsv", "review_105.tsv"):
    tags.update(Table.read(OUT / name, format="ascii.tab")["target_id", "kind"].iterrows())
table = Table({"Class": list(LABELS)})
for name, total in (("baseline", 3916), ("ubersed", 105)):
    rule = classes[classes[name].filled("") != ""]["TARGETID", "class"].iterrows()
    kind = Counter(tags[i] if i in tags else RULE[c] for i, c in rule)
    table[name] = [sum(kind[k] for k in kinds) for kinds in LABELS.values()]
    assert table[name].sum() == total
    table[f"{name}_percent"] = (100 * table[name] / total).round(1)
table.write(OUT / "census_table.ecsv", overwrite=True)
table.write(
    OUT / "census_table.tex",
    format="ascii.latex",
    names=["Class", "Baseline", r"\%", "UberSED", r"\% "],
    latexdict={"tablefoot": r"\par " + NOTE},
    overwrite=True,
)
table.pprint_all()
