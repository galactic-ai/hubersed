"""Overlap of the baseline and v2 outliers by set, and the classes of those that leave or are new.

QUESTION: per set, how many baseline outliers stay outliers of the improved (v2) model, how many leave,
how many are new, and what classes are the leavers and the new ones?
HYPOTHESIS: none registered; this counts the census tables.
INPUTS: results/2026-11-24_outlier_census/collect.tsv (the 310 baseline outliers) and
results/2026-11-25_v2_outlier_census/collect.tsv (the 185 v2 outliers), columns target_id, branch
(full, cont or both) and cls (final class).
SEED: none.
COMMAND: ``uv run --no-sync python experiments/2026-11-25_v2_outlier_census/overlap.py``.
RESULT: see overlap.txt.
FIGURES: none (overlap.txt in results/2026-11-25_v2_outlier_census/).
Assumptions: a galaxy in both sets counts in each; leavers carry their baseline class, new ones their
v2 class.
"""

# %%
import pandas as pd

from hubersed.paths import PATHS

RES = PATHS["RESULTS"]
BASE = RES / "2026-11-24_outlier_census" / "collect.tsv"
V2 = RES / "2026-11-25_v2_outlier_census" / "collect.tsv"
OUT = RES / "2026-11-25_v2_outlier_census" / "overlap.txt"
SETS = {"full": ("full", "both"), "continuum": ("cont", "both")}

base = pd.read_csv(BASE, sep="\t", dtype={"target_id": "int64"})
v2 = pd.read_csv(V2, sep="\t", dtype={"target_id": "int64"})
assert len(base) == 310 and len(v2) == 185, (len(base), len(v2))
lines = []


def say(text=""):
    """Print ``text`` and keep it for the output file."""
    print(text)
    lines.append(text)


def ids(d, branches):
    """Return the target ids of ``d`` whose branch is in ``branches``."""
    return set(d.loc[d["branch"].isin(branches), "target_id"])


# %% overlap, all outliers and per set
b_all, v_all = set(base["target_id"]), set(v2["target_id"])
say(f"all: baseline {len(b_all)}, v2 {len(v_all)}; shared {len(b_all & v_all)}, leave "
    f"{len(b_all - v_all)}, new {len(v_all - b_all)}")  # fmt: skip
for name, branches in SETS.items():
    b, v = ids(base, branches), ids(v2, branches)
    say(f"{name} set (incl. both): baseline {len(b)}, v2 {len(v)}; shared {len(b & v)}, leave "
        f"{len(b - v)}, new {len(v - b)}")  # fmt: skip
both = ids(base, ("both",)) & ids(v2, ("both",))
say(f"in both sets under both models: {len(both)}")

# %% classes of the leavers (baseline class) and the new ones (v2 class), by their own branch
leave = base[~base["target_id"].isin(v_all)]
new = v2[~v2["target_id"].isin(b_all)]
for title, d in (("leave the outliers (baseline class, baseline branch)", leave),
                 ("new outliers (v2 class, v2 branch)", new)):  # fmt: skip
    say()
    say(f"{title}: {len(d)}")
    t = pd.crosstab(d["cls"], d["branch"], margins=True, margins_name="all")
    say(t.to_string())
OUT.write_text("\n".join(lines) + "\n")
print(f"wrote {OUT}")
