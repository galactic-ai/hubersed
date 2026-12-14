"""Finer subclasses of the emission_line outliers by their coverage in the MILES + Cue mocks.

A predictive check: the band EWs of ew.py are measured the same way on DESI and on the noiseless
mocks, and noise enters once, through each galaxy's 2 sigma error ellipse with diagonal errors, as
2026-11-14_emline_outlier_coverage. Planes: BPT (log [NII]/Ha, log [OIII]/Hb), WHAN (log [NII]/Ha,
log EW(Ha)), log EW(Ha) alone, and each BPT ratio alone for the sub-label. A plane needs every EW
it uses finite and positive. Mocks inside: 0 outside, 1-50 tail, more covered. Subclasses, first
match wins: masked_gap, broad, ratio_off_grid, ew_extreme, weak_dig, off_other, no_lines, covered.
QUESTION: why does each emission_line outlier fall outside what the mocks cover?
HYPOTHESIS: none registered.
INPUTS: results/2026-12-13_both_pairs_census/{ew.npz (ew.py), census.tsv (seed.py), rules.tsv},
visual_tags.tsv here.
SEED: none.
COMMAND: ``uv run python experiments/2026-12-13_both_pairs_census/emline.py``.
RESULT: pending.
FIGURES: none (emline.tsv, emline.txt).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

from hubersed.paths import PATHS

HERE = Path(__file__).resolve().parent
OUT = PATHS["RESULTS"] / HERE.name
PLANES = {"bpt": ("n2", "o3"), "whan": ("n2", "ew"), "ha": ("ew",), "n2": ("n2",), "o3": ("o3",)}
LEVELS = (0.9545, 0.9973)  # 2 and 3 sigma


def axes(e, side):
    """Return the log values and their errors of the plane axes, NaN where an EW is not > 0."""
    g = {k: e[f"{side}_{k}"] for k in ("ha", "nii", "hb", "oiii")}
    g = {k: np.where(v > 0, v, np.nan) for k, v in g.items()}
    x = {"n2": np.log10(g["nii"] / g["ha"]), "o3": np.log10(g["oiii"] / g["hb"])}
    x["ew"] = np.log10(g["ha"])
    if side == "mock":
        return x, None
    r = {k: e[f"desi_{k}_err"] / g[k] for k in g}
    s = {"n2": np.hypot(r["nii"], r["ha"]), "o3": np.hypot(r["oiii"], r["hb"]), "ew": r["ha"]}
    return x, {k: v / np.log(10) for k, v in s.items()}


def n_in(x, s, m, dims):
    """Return the number of mocks inside each galaxy's ellipse at each level, -1 if unmeasured."""
    xs, ss = np.stack([x[k] for k in dims], 1), np.stack([s[k] for k in dims], 1)
    ms = np.stack([m[k] for k in dims], 1)
    ms = ms[np.isfinite(ms).all(1)]
    cut = chi2.ppf(LEVELS, len(dims))
    ok = np.isfinite(xs).all(1) & np.isfinite(ss).all(1)
    out = np.full((len(xs), len(LEVELS)), -1)
    for a in np.array_split(np.flatnonzero(ok), max(1, ok.sum() // 20)):
        d = (((ms[None] - xs[a, None]) / ss[a, None]) ** 2).sum(2)
        out[a] = (d[..., None] < cut).sum(1)
    return out


e = dict(np.load(OUT / "ew.npz"))
x, s = axes(e, "desi")
m, _ = axes(e, "mock")
cnt = {p: n_in(x, s, m, dims) for p, dims in PLANES.items()}
tab = pd.DataFrame({"target_id": e["desi_tid"]})
c = pd.read_csv(
    OUT / "census.tsv", sep="\t", usecols=["target_id", "census_class", "em_prob_broad"]
)
t = pd.read_csv(HERE / "visual_tags.tsv", sep="\t", keep_default_na=False)
tab = tab.merge(c, on="target_id", how="left").merge(t, on="target_id", how="left", validate="1:1")
gap = ((e["desi_ha_good"] < 0.5) | (e["desi_oiii_good"] < 0.5)) & tab["note"].str.contains("gap")
med = np.nanmedian(m["ew"])  # mock median log EW(Ha), over mocks with EW(Ha) > 0


def subclass(lvl, tail):
    """Return the first-match subclass and the BPT sub-label at one ellipse level and tail cut."""
    off = {p: (n[:, lvl] >= 0) & (n[:, lvl] <= tail) for p, n in cnt.items()}
    cls = np.select(
        [gap, tab["em_prob_broad"] > 0.5, off["bpt"], off["ha"] & (x["ew"] > med),
         off["whan"] & (x["ew"] < med), off["bpt"] | off["whan"] | off["ha"],
         (cnt["bpt"][:, 0] < 0) & (cnt["whan"][:, 0] < 0) & (cnt["ha"][:, 0] < 0)],
        ["masked_gap", "broad", "ratio_off_grid", "ew_extreme", "weak_dig", "off_other",
         "no_lines"],
        "covered",
    )  # fmt: skip
    sub = np.select(
        [off["n2"] & off["o3"], off["n2"], off["o3"]], ["both", "nii_ha", "oiii_hb"], "combination"
    )
    return cls, np.where(cls == "ratio_off_grid", sub, "")


tab["subclass"], tab["sub_label"] = subclass(0, 50)
for p, n in cnt.items():
    tab[f"n_{p}"] = n[:, 0]
cols = ["target_id", *(f"n_{p}" for p in PLANES), "subclass", "sub_label"]
tab[cols].to_csv(OUT / "emline.tsv", sep="\t", index=False)
cen, new = tab[tab["source"] == "census"], tab[tab["source"] == "new"]
sens = {f"{q} sigma, tail {k}": pd.Series(subclass(i, k)[0]).value_counts().to_dict()
        for i, q, k in ((1, 3, 50), (0, 2, 25), (0, 2, 100))}  # fmt: skip
text = "\n".join([
    f"## subclass, {len(tab)} emission_line outliers: {tab['subclass'].value_counts().to_dict()}",
    f"## ratio_off_grid sub-label: "
    f"{tab.loc[tab['sub_label'] != '', 'sub_label'].value_counts().to_dict()}",
    f"## mock median log EW(Ha) {med:.2f}", "",
    f"## census class x subclass, the {len(cen)} census rows",
    pd.crosstab(cen["census_class"], cen["subclass"], margins=True).to_string(), "",
    f"## visual tag x subclass, the {len(new)} tagged rows (gap: a note with a masked gap)",
    pd.crosstab(new["tag"].where(~new["note"].str.contains("gap"), "new (gap)"),
                new["subclass"], margins=True).to_string(), "",
    "## sensitivity, subclass counts", *(f"{k}: {v}" for k, v in sens.items()),
])  # fmt: skip
(OUT / "emline.txt").write_text(text + "\n")
print(text)
