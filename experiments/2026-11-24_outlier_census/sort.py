"""Copy each census figure into a folder named after its final class.

The final class comes from collect.tsv (the gallery92 or visual tag, or the review.tsv class).
Copies only. A figure whose class changed is copied from its old folder. The top-level figures that
have an identical copy are listed for removal by hand, and so are copies left in another class
folder.
INPUTS: results/2026-11-24_outlier_census/{collect.tsv, <NNN>_<TARGETID>.png} (collect.py,
analysis.py).
COMMAND: ``uv run python experiments/2026-11-24_outlier_census/sort.py``.
OUTPUT: results/2026-11-24_outlier_census/<class>/<NNN>_<TARGETID>.png, sorted_originals.txt and
sort.txt.
"""

import filecmp
import shutil

import pandas as pd

from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-11-24_outlier_census"
CLASSES = ("bad_data", "bad_sky", "star", "fibre", "agn", "composite", "emission_line", "psb",
           "quiescent", "transient")  # fmt: skip


def classes():
    """Return the final class of each figure, by figure file name."""
    d = pd.read_csv(OUT / "collect.tsv", sep="\t", keep_default_na=False, dtype={"nn": str})
    return {f"{n}_{t}.png": c for n, t, c in zip(d["nn"], d["target_id"], d["cls"], strict=True)}


def main():
    """Copy the classed figures and write the removal list and the summary."""
    cls = classes()
    for name, c in cls.items():
        (OUT / c).mkdir(exist_ok=True)
        if not (OUT / c / name).exists():
            src = [OUT / name] + [OUT / k / name for k in CLASSES]
            shutil.copy2(next(p for p in src if p.exists()), OUT / c / name)
    remove = [
        n
        for n, c in cls.items()
        if (OUT / n).exists() and filecmp.cmp(OUT / n, OUT / c / n, shallow=False)
    ]
    stale = [f"{c}/{p.name}" for c in CLASSES if (OUT / c).is_dir()
             for p in (OUT / c).glob("*.png") if cls.get(p.name) != c]  # fmt: skip
    (OUT / "sorted_originals.txt").write_text("".join(f"{n}\n" for n in sorted(remove + stale)))
    counts = pd.Series(cls).value_counts()
    left = len(list(OUT.glob("[0-9]*_*.png"))) - len(remove)
    text = (
        f"classed {len(cls)} figures; top-level copies to remove {len(remove)}; "
        f"stale folder copies {len(stale)}; unsorted after removal {left}\n" + counts.to_string()
    )
    print(text)
    (OUT / "sort.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
