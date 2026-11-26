"""Screen the BGS parent with the FastSpecFit Iron VAC v4.0 instead of v2.1 and compare.

QUESTION: does moving from VAC v2.1 to v4.0 change the 105,118 scored sample, and which galaxies,
outliers and case studies does it move?
HYPOTHESIS: changes sit near the line S/N thresholds of the weak-gas and BPT steps, a few hundred
galaxies at most; both case studies stay.
INPUTS: data/fastspecfit_v4.0/fastspec-iron-sv3-bright.fits (v4.0, fastspecfit 3.6.1,
chabrier-2.2.0, sha256 as in DESI's v4.0 catalogs sum file); data/fastspec-iron-sv3-bright.fits
(v2.1); the rules, S/N cache and inputs of 2026-11-20_survey_screen; the outliers of
2026-11-20_bgs_rescore.
SEED: none.
COMMAND: ``uv run python experiments/2026-11-23_vac_v4_screen/analysis.py``.
RESULT: v4.0 scores 105,339 against 105,118 for v2.1, with 104,635 in both. Steps 1 to 6 give the
same counts. All changes are at the last steps: 483 leave as BPT AGN under v4.0, and 704 enter
(691 were BPT AGN under v2.1, 13 PSF with weak gas). 8 of the 301 baseline outliers and 1 of the
173 v2 outliers leave; both case studies stay. Median Halpha flux v4.0/v2.1 is 1.020 over 59,012
galaxies. The hypothesis holds for where the changes sit, not for their size (1,187 swaps).
FIGURES: none (analysis.txt, screen.txt and scored_bgs.npz per version).
Assumptions: same rules and thresholds; Gaia and morphology of new targets from the same services
as 2026-11-20, queried 2026-11-23; v4.0 line fluxes are the same quantity as v2.1 (same columns).
The 704 that enter have no outlier score yet.
"""

# %%
import importlib.util
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from astropy.io import fits

from hubersed.paths import PATHS

HERE = Path(__file__).resolve().parent
SCREEN = HERE.parent / "2026-11-20_survey_screen" / "screen.py"
OLD = PATHS["RESULTS"] / "2026-11-20_survey_screen"
OUT = PATHS["RESULTS"] / "2026-11-23_vac_v4_screen"
VAC2 = PATHS["DATA"] / "fastspec-iron-sv3-bright.fits"
VAC4 = PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits"
RESCORE = PATHS["RESULTS"] / "2026-11-20_bgs_rescore"
CASES = {"emission-line case": 39627770174637084, "continuum case": 39627757533007793}


def screen_module():
    """Load screen.py of 2026-11-20_survey_screen."""
    spec = importlib.util.spec_from_file_location("survey_screen", SCREEN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def halpha_ratio(scored):
    """Return the median v4.0 over v2.1 Halpha flux of scored galaxies with S/N > 5 in both."""
    flux = {}
    for name, p in (("v2", VAC2), ("v4", VAC4)):
        with fits.open(p, memmap=True) as h:
            d, md = h["FASTSPEC"].data, h["METADATA"].data
            tid = np.asarray(md["TARGETID"]).astype(np.int64)
            f = np.asarray(d["HALPHA_FLUX"], float)
            snr = f * np.sqrt(np.clip(np.asarray(d["HALPHA_FLUX_IVAR"], float), 0, None))
            flux[name] = {t: f[i] for i, t in enumerate(tid) if snr[i] > 5}
    both = [t for t in scored.tolist() if t in flux["v2"] and t in flux["v4"]]
    r = np.array([flux["v4"][t] / flux["v2"][t] for t in both])
    return np.median(r), len(both)


# %%
s = screen_module()
# v2.1 rerun for the first failing step of each galaxy; its inputs are the 11-20 caches
(OUT / "v2.1" / "inputs").mkdir(parents=True, exist_ok=True)
for f in (OLD / "inputs").iterdir():
    shutil.copy2(f, OUT / "v2.1" / "inputs" / f.name)
r2 = s.main(VAC2, OUT / "v2.1", OLD / "snr_parent.npz")
ref = np.load(OLD / "scored_bgs.npz")["keep"]
assert np.array_equal(r2["scored"], ref), "the v2.1 rerun does not give back the 11-20 sample"
r4 = s.main(VAC4, OUT / "v4.0", OLD / "snr_parent.npz")

# %%
parent = r2["parent"]
assert np.array_equal(parent, r4["parent"])
s2, s4 = set(r2["scored"].tolist()), set(r4["scored"].tolist())
left = sorted(s2 - s4)
entered = sorted(s4 - s2)
pos = {t: i for i, t in enumerate(parent.tolist())}
lines = [
    f"scored v2.1 {len(s2)}, v4.0 {len(s4)}; in both {len(s2 & s4)}",
    f"left with v4.0: {len(left)}, by v4.0 step {dict(Counter(r4['fail'][pos[t]] for t in left))}",
    f"entered with v4.0: {len(entered)}, by v2.1 step "
    f"{dict(Counter(r2['fail'][pos[t]] for t in entered))}",
    "",
]
for tag, f in (("baseline", "outliers_bgs.npz"), ("v2 mocks", "outliers_bgs_v2.npz")):
    o = np.load(RESCORE / f)
    ids = np.union1d(o["full"], o["cont"])
    gone = [int(t) for t in ids if int(t) not in s4]
    lines.append(f"{tag} outliers {ids.size}: {len(gone)} leave with v4.0 {gone}")
for name, t in CASES.items():
    lines.append(f"{name} {t}: in v4.0 sample {t in s4}, v4.0 step '{r4['fail'][pos[t]]}'")
ratio, n = halpha_ratio(np.array(sorted(s2 & s4)))
lines += ["", f"median Halpha flux v4.0/v2.1 over {n} galaxies with S/N > 5 in both: {ratio:.4f}"]
text = "\n".join(lines)
(OUT / "analysis.txt").write_text(text + "\n")
print(text)
