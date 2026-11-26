"""Score the v4.0 VAC scored sample with the baseline and v2 flows and apply the outlier rules.

QUESTION: how do the baseline (301) and v2 (173) outlier sets change on the 105,339 galaxies of the
FastSpecFit v4.0 screen, and which of the 704 galaxies that enter are outliers?
HYPOTHESIS: none stated before the run. Check first: on the 104,635 galaxies shared with the
2026-11-20 sample, the outliers equal the 2026-11-20 outliers, since each flag depends only on the
galaxy.
INPUTS: results/2026-11-23_vac_v4_screen/v4.0/scored_bgs.npz; the functions, latents, checkpoints,
flows, thresholds and SIMBAD caches of experiments/2026-11-20_bgs_rescore/rescore.py; its outputs
outliers_bgs.npz and outliers_bgs_v2.npz for the check.
SEED: none.
COMMAND: ``uv run python experiments/2026-11-23_vac_v4_rescore/rescore.py``.
RESULT: the shared galaxies give the 2026-11-20 outliers for both flow sets (log p within 5.4e-3
of the saved values; 215 spectra encoded here). Baseline: 310 outliers (full 232, cont 91, both
13), the 301 minus 8 that left the sample plus 17 of the 704 that entered. v2: 185 (full 100,
cont 91, both 6), the 173 minus 1 plus 13 new. SIMBAD queries: 0 baseline, 6 v2.
FIGURES: none (rescore.txt, outliers_bgs.npz, outliers_bgs_v2.npz).
Assumptions: same flows, thresholds, voting and SIMBAD rules as 2026-11-20. 691 of the 704 that
entered were BPT AGN under v2.1, so the new outliers sit near the AGN boundary. None of them has
been through the gallery, repeat or data-quality checks.
"""

import csv
import importlib.util
from pathlib import Path

import numpy as np

from hubersed.paths import PATHS

HERE = Path(__file__).resolve().parent
RES = PATHS["RESULTS"]
OUT = RES / "2026-11-23_vac_v4_rescore"
OLD = RES / "2026-11-20_bgs_rescore"
SAMPLE = RES / "2026-11-23_vac_v4_screen" / "v4.0" / "scored_bgs.npz"
OLD_SAMPLE = RES / "2026-11-20_survey_screen" / "scored_bgs.npz"
RUNS = (
    ("baseline", RES / "noised_cue_meanzero_wide_flow", ""),
    ("v2 mocks", RES / "2026-11-09_mocks_v2_outliers" / "flows", "_v2"),
)


def rescore_module():
    """Load rescore.py of 2026-11-20_bgs_rescore."""
    path = HERE.parent / "2026-11-20_bgs_rescore" / "rescore.py"
    spec = importlib.util.spec_from_file_location("bgs_rescore", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    """Score the v4.0 sample with both flow sets, check the shared galaxies, write the sets."""
    OUT.mkdir(parents=True, exist_ok=True)
    r = rescore_module()
    cache = r.simbad_cache()
    # new SIMBAD queries go to this experiment's cache, not the 2026-11-20 one
    r.NEW_CACHE = OUT / "simbad_new.csv"
    if r.NEW_CACHE.exists():
        with open(r.NEW_CACHE) as f:
            for row in csv.DictReader(f):
                cache[int(row["target_id"])] = row["flagged"] == "True"

    keep = np.sort(np.load(SAMPLE)["keep"].astype(np.int64))
    old_keep = np.load(OLD_SAMPLE)["keep"].astype(np.int64)
    shared = set(np.intersect1d(keep, old_keep).tolist())
    entered = set(np.setdiff1d(keep, old_keep).tolist())
    models = {}
    lines = [f"v4.0 scored sample {keep.size}; shared with 2026-11-20 {len(shared)}"]
    for name, flows, sfx in RUNS:
        lines.append(f"{name} flows ({flows.name})")
        full, cont = r.outliers(keep, models, lines, flows)
        todo = sorted(t for t in full | cont if t not in cache)
        lines.append(f"  candidates full {len(full)}, cont {len(cont)}; SIMBAD queries {len(todo)}")
        if todo:
            r.query_simbad(todo, cache)
        full = {t for t in full if not cache[t]}
        cont = {t for t in cont if not cache[t]}
        old = np.load(OLD / f"outliers_bgs{sfx}.npz")
        old_union = set(np.union1d(old["full"], old["cont"]).tolist())
        union = full | cont
        same = (union & shared) == (old_union & shared)
        assert same, f"{name}: outliers on the shared galaxies differ from 2026-11-20"
        lines += [
            f"  after SIMBAD: full {len(full)}, cont {len(cont)}, both {len(full & cont)}, "
            f"union {len(union)}",
            f"  shared galaxies give the 2026-11-20 outliers: {same}",
            f"  2026-11-20 outliers {len(old_union)}: dropped {sorted(old_union - union)}",
            f"  new among the {len(entered)} that entered: {sorted(union & entered)}",
        ]
        np.savez(
            OUT / f"outliers_bgs{sfx}.npz", full=np.array(sorted(full)), cont=np.array(sorted(cont))
        )
    text = "\n".join(lines)
    (OUT / "rescore.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
