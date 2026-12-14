"""Visual tag of every outlier figure: the 2026-11-24 census class, else the blind tag in tags_raw.

Figures with neither go to new batch lists of about 66 for the taggers (tag_instructions.txt).
Once none are left, the script writes visual_tags.tsv for compare.py.
INPUTS: figures.tsv (analysis.py), sample.tsv (sample.py) and tags_raw/batch*.tsv.
COMMAND: ``uv run python experiments/2026-12-13_both_pairs_census/tags.py``.
OUTPUT: visual_tags.tsv here (nn, target_id, tag, source, note), or tags_raw/batchNN.list.
RESULT: 2026-12-14. 3,899 tagged: 287 census classes, 3,612 blind tags (1,736 in batches 55-81).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from hubersed.paths import PATHS

HERE = Path(__file__).resolve().parent
OUT = PATHS["RESULTS"] / HERE.name
RAW = OUT / "tags_raw"

fig = pd.read_csv(OUT / "figures.tsv", sep="\t", dtype={"nn": str})
cen = pd.read_csv(OUT / "sample.tsv", sep="\t", usecols=["target_id", "census_class"],
                  keep_default_na=False)  # fmt: skip
raw = pd.concat(
    pd.read_csv(f, sep="\t", names=["old_nn", "target_id", "tag", "note"], keep_default_na=False)
    for f in sorted(RAW.glob("batch*.tsv"))
)
assert raw["target_id"].is_unique
d = fig.merge(cen, on="target_id", validate="1:1").merge(
    raw[["target_id", "tag", "note"]], on="target_id", how="left", validate="1:1"
)
d[["tag", "note"]] = d[["tag", "note"]].fillna("")
census = d["census_class"] != ""
d.loc[census, "tag"] = d.loc[census, "census_class"]
d.loc[census, "note"] = ""
d["source"] = np.where(census, "census", np.where(d["tag"] != "", "new", ""))
todo = d[d["tag"] == ""]
if len(todo):
    start = 1 + max(int(f.stem[5:]) for f in RAW.glob("batch*.*"))
    paths = [f"{OUT}/{n}_{t}.png" for n, t in zip(todo["nn"], todo["target_id"], strict=True)]
    for k, part in enumerate(np.array_split(paths, -(-len(paths) // 66)), start):
        (RAW / f"batch{k:02d}.list").write_text("\n".join(part) + "\n")
    print(f"{len(todo)} of {len(d)} untagged: batch lists {start} to {k}")
else:
    d[["nn", "target_id", "tag", "source", "note"]].to_csv(HERE / "visual_tags.tsv", sep="\t",
                                                           index=False)  # fmt: skip
    print(d.groupby("source")["tag"].value_counts().to_string())
