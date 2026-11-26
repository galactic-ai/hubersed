"""Copy each v2 figure that already has a class into a folder named after that class.

A class is pre_class of sample.tsv (the census final class in the 310 with the same branch, the
gallery92 tag or the reviewed gallery105 class), else the review_class of review.tsv, written after
the visual tags and their check (check_needs_tag.md). Copies only. The top-level
figures that now have an identical copy are listed for removal by hand, so the figures left at the
top level are the ones to tag.
INPUTS: results/2026-11-25_v2_outlier_census/{sample.tsv, <NNN>_<TARGETID>.png} (sample.py,
analysis.py), experiments/2026-11-25_v2_outlier_census/review.tsv.
COMMAND: ``uv run python experiments/2026-11-25_v2_outlier_census/sort.py``.
OUTPUT: results/2026-11-25_v2_outlier_census/<class>/<NNN>_<TARGETID>.png, sorted_originals.txt
and sort.txt.
"""

import filecmp
import shutil
from pathlib import Path

import pandas as pd

from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / Path(__file__).resolve().parent.name


def classes():
    """Return the class of each figure that has one, by file name."""
    d = pd.read_csv(OUT / "sample.tsv", sep="\t", keep_default_na=False)
    rv = pd.read_csv(Path(__file__).with_name("review.tsv"), sep="\t", keep_default_na=False)
    rc = dict(zip(rv["target_id"].astype("int64"), rv["review_class"], strict=True))
    out = {}
    for k, (t, c) in enumerate(zip(d["target_id"], d["pre_class"], strict=True), 1):
        assert not (c and rc.get(t)), f"{t} has both a pre_class and a review_class"
        if c or rc.get(t):
            out[f"{k:03d}_{t}.png"] = c or rc[t]
    return out


def main():
    """Copy the classed figures and write the removal list and the summary."""
    cls = classes()
    for name, c in cls.items():
        (OUT / c).mkdir(exist_ok=True)
        if not (OUT / c / name).exists():
            shutil.copy2(OUT / name, OUT / c / name)
    remove = [n for n, c in cls.items()
              if (OUT / n).exists() and filecmp.cmp(OUT / n, OUT / c / n, shallow=False)]  # fmt: skip
    (OUT / "sorted_originals.txt").write_text("".join(f"{n}\n" for n in sorted(remove)))
    left = len(list(OUT.glob("[0-9]*_*.png"))) - len(remove)
    text = (
        f"classed {len(cls)} figures; top-level copies to remove {len(remove)}; "
        f"left to tag after removal {left}\n" + pd.Series(cls).value_counts().to_string()
    )
    print(text)
    (OUT / "sort.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
