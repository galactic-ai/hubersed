"""The both-pairs outliers (plain conformal BH, q = 0.1) with their 2026-11-24 census class.

INPUTS: results/2026-12-13_both_pairs_outlier_list/outliers_q10.csv,
results/2026-11-24_outlier_census/collect.tsv.
COMMAND: ``uv run python experiments/2026-12-13_both_pairs_census/sample.py``.
OUTPUT: results/2026-12-13_both_pairs_census/sample.tsv.
RESULT: 2026-12-13. 3,899 outliers, 287 of them in the census.
"""

from pathlib import Path

from astropy.table import Table, join

from hubersed.paths import PATHS

HERE = Path(__file__).resolve().parent
OUT = PATHS["RESULTS"] / HERE.name

lst = Table.read(PATHS["RESULTS"] / "2026-12-13_both_pairs_outlier_list" / "outliers_q10.csv",
                 format="ascii.csv")  # fmt: skip
lst.rename_columns(["TARGETID", "tier_q05"], ["target_id", "q05"])
lst = lst["target_id", "z", "snr_med", "u", "q05"]
cen = Table.read(PATHS["RESULTS"] / "2026-11-24_outlier_census" / "collect.tsv",
                 format="ascii.tab")["target_id", "cls", "branch"]  # fmt: skip
cen.rename_columns(["cls", "branch"], ["census_class", "census_branch"])
d = join(lst, cen, keys="target_id", join_type="left")
d.sort("target_id")
d = d.filled("")
assert len(d) == len(lst) == len(set(d["target_id"]))
OUT.mkdir(parents=True, exist_ok=True)
d.write(OUT / "sample.tsv", format="ascii.tab", overwrite=True)
print(f"{len(d)} outliers, {(d['census_class'] != '').sum()} in the census")
