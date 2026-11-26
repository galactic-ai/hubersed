"""Final classes of the 185 v2 outliers, compared with the 310 baseline outliers of the census.

QUESTION: what are the 185 v2 outliers in the census classes, and how do they differ from the 310?
HYPOTHESIS (registered 2026-11-25, sample.py): fewer emission_line outliers than the 310's 221, a
larger share of artifacts, and a group of narrow-line dwarfs from the v2 line-width prior.
The final class is pre_class of sample.tsv, else review_class of review.tsv. The narrow-line test
compares the share of emission_line rows with EmFit narrow Halpha sigma < 32 km/s.
INPUTS: results/2026-11-25_v2_outlier_census/{census.tsv, sample.tsv} (seed.py, sample.py),
review.tsv here, results/2026-11-24_outlier_census/collect.tsv (the 310).
SEED: none.
COMMAND: ``uv run python experiments/2026-11-25_v2_outlier_census/collect.py``.
RESULT: 2026-11-25. emission_line 105 of 185 (56.8 +- 3.6%) against 221 of 310 (71.3 +- 2.6%), so H1
holds. Artifacts 13.0 +- 2.5% against 16.5 +- 2.1% and narrow Halpha 75.0 +- 4.4% against
75.9 +- 3.1%, so H2 and H3 do not. Not hypothesised: psb 25 (13.5%, all cont) against 0.
Assumptions: classes carried from the census, gallery92 and gallery105 reviews without a recheck;
005 is composite by the census rules (unsure); the two sets share 79 targets, so the errors are not
independent; v2 mocks are the step-5/6 model.
FIGURES: none (collect.tsv and collect.txt in results/2026-11-25_v2_outlier_census/).
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from hubersed.paths import PATHS

HERE = Path(__file__).resolve().parent
OUT = PATHS["RESULTS"] / HERE.name
BASE = PATHS["RESULTS"] / "2026-11-24_outlier_census" / "collect.tsv"
SIG_EDGE = 32.0  # km/s, as seed.py


def census_classes():
    """Return the artifact and physical class names of the census collect.py."""
    path = HERE.parent / "2026-11-24_outlier_census" / "collect.py"
    spec = importlib.util.spec_from_file_location("census_collect", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.ARTIFACT, mod.PHYSICAL


def share(k, n):
    """Return k/n with its binomial standard error, as text."""
    p = k / n
    return f"{k}/{n} = {p:.1%} +- {np.sqrt(p * (1 - p) / n):.1%}"


def by_set(d, artifact, physical):
    """Return the class counts by set, with artifact and physical subtotals."""
    sets = ("full", "cont", "both")

    def row(name, mask):
        n = [int((mask & (d["branch"] == s)).sum()) for s in sets]
        return f"{name:16s} " + " ".join(f"{v:4d}" for v in n) + f" {sum(n):4d}"

    out = []
    for kind, names in (("artifacts", artifact), ("physical", physical)):
        out.append(row(kind, d["cls"].isin(names)))
        out += [row(f"  {c}", d["cls"] == c) for c in names if (d["cls"] == c).any()]
    out.append(row("all", d["cls"] != ""))
    return out


def repeat_lines(d):
    """Return the usable, robust and cleared repeat counts of each set."""
    out = []
    for b in ("full", "cont"):
        st = [dict(p.split(":") for p in s.split(";")).get(b) for s in d["repeat_state"]]
        st = pd.Series([s for s in st if s is not None])
        usable = st.isin(["robust", "cleared", "mixed"])
        out.append(f"repeats {b}: {len(st)} outliers, usable {int(usable.sum())}, robust "
                   f"{int((st == 'robust').sum())}, cleared {int((st == 'cleared').sum())}, mixed "
                   f"{int((st == 'mixed').sum())}")  # fmt: skip
    return out


def psb_lines(d):
    """Return the redshift and index ranges of the psb rows."""
    p = d[d["cls"] == "psb"]
    return [
        f"psb: {len(p)}, branch {p['branch'].value_counts().to_dict()}, z {p['z'].min():.3f}-"
        f"{p['z'].max():.3f} ({int((p['z'] >= 0.45).sum())} at z >= 0.45), HdA {p['hda'].min():.1f}-{p['hda'].max():.1f} A (median "
        f"{p['hda'].median():.1f}), Dn4000 {p['fs_dn4000'].min():.2f}-{p['fs_dn4000'].max():.2f}, "
        f"EW[OII] {p['fs_ew_oii'].min():.1f}-{p['fs_ew_oii'].max():.1f} A, goto_like "
        f"{int(p['goto_like'].sum())}",
    ]


def narrow(d):
    """Return the emission_line rows with an EmFit sigma, and how many are below SIG_EDGE."""
    s = d.loc[d["cls"] == "emission_line", "em_ha_n_sigma"].dropna()
    return len(s), int((s < SIG_EDGE).sum())


def main():
    """Write collect.tsv and the comparison collect.txt."""
    artifact, physical = census_classes()
    d = pd.read_csv(OUT / "census.tsv", sep="\t", keep_default_na=False, na_values=[""],
                    dtype={"nn": str})  # fmt: skip
    d["pre_class"] = d["pre_class"].fillna("")
    d["pre_source"] = d["pre_source"].fillna("")
    rv = pd.read_csv(HERE / "review.tsv", sep="\t", keep_default_na=False, dtype={"nn": str})
    rc = dict(zip(rv["target_id"].astype("int64"), rv["review_class"], strict=True))
    note = dict(zip(rv["target_id"].astype("int64"), rv["review_note"], strict=True))
    d["cls"] = [p or rc.get(t, "") for p, t in zip(d["pre_class"], d["target_id"], strict=True)]
    d["source"] = [s or ("review" if rc.get(t) else "")
                   for s, t in zip(d["pre_source"], d["target_id"], strict=True)]  # fmt: skip
    d["review_note"] = d["target_id"].map(note).fillna("")
    assert (d["cls"] != "").all(), d.loc[d["cls"] == "", "nn"].tolist()
    assert d["cls"].isin(artifact + physical).all(), set(d["cls"]) - set(artifact + physical)
    d["kind"] = np.where(d["cls"].isin(artifact), "artifact", "physical")
    d.to_csv(OUT / "collect.tsv", sep="\t", index=False)

    b = pd.read_csv(BASE, sep="\t", keep_default_na=False, na_values=[""])
    nv, nb = len(d), len(b)
    order = list(physical) + list(artifact)
    rows = []
    for c in order:
        cv, cb = int((d["cls"] == c).sum()), int((b["cls"] == c).sum())
        rows.append(f"{c:14s} v2 {cv:4d} ({cv / nv:6.1%})   baseline {cb:4d} ({cb / nb:6.1%})")
    av, ab = int((d["kind"] == "artifact").sum()), int((b["kind"] == "artifact").sum())
    sv, kv = narrow(d)
    sb, kb = narrow(b)
    lines = [
        f"v2 {nv} outliers, baseline {nb}. Class sources (v2): "
        f"{d['source'].value_counts().to_dict()}",
        "",
        *rows,
        "",
        f"H1 emission_line: v2 {share(int((d['cls'] == 'emission_line').sum()), nv)}, baseline "
        f"{share(int((b['cls'] == 'emission_line').sum()), nb)}",
        f"H2 artifact share: v2 {share(av, nv)}, baseline {share(ab, nb)}",
        f"H3 emission_line with EmFit narrow Halpha sigma < {SIG_EDGE:.0f} km/s: v2 {share(kv, sv)}, "
        f"baseline {share(kb, sb)}",
        "",
        "v2 class by branch:",
        pd.crosstab(d["cls"], d["branch"], margins=True).to_string(),
        "",
        "",
        "v2 by set, as Table tab:census (full only, continuum only, both, total):",
        *by_set(d, artifact, physical),
        "",
        *repeat_lines(d),
        "",
        f"psb rows: {d.loc[d['cls'] == 'psb', 'nn'].tolist()}",
        *psb_lines(d),
        f"unsure reviews: {d.loc[d['review_note'].str.contains('idk'), 'nn'].tolist()}",
    ]
    text = "\n".join(lines)
    print(text)
    (OUT / "collect.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
