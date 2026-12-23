"""Outliers of the baseline and the UberSED mocks, from a continuum cut and then a line cut.

QUESTION: how many DESI galaxies do the UberSED mocks (improved prior, C3K ER, bank R, masked lines)
flag, against the baseline mocks of 2026-12-13_desi_matched_mocks?
HYPOTHESIS: fewer than the baseline.
INPUTS: scores.npz of flows.sh and of the baseline in results/2026-12-13_both_pairs_outlier_list;
sample.npz of scripts/quality_cuts.py.
SEED: none.
COMMAND: ``uv run python experiments/2026-12-14_ubersed_mocks/analysis.py``.
RESULT: 2026-12-23. Of 111,406 galaxies the baseline flags 3,916 (1,440 continuum, 2,476 lines) and
UberSED 105 (83, 22), 99 of them in both. About 111 per cut are expected by chance.
Assumptions: the calibration mocks stand for DESI's inliers, though their S/N runs higher.
FIGURES: none. outliers.tsv has one row per flagged galaxy with the cut that flags it in each run.
"""

import numpy as np
from astropy.table import Table, join

from hubersed.detect.outlier_flows import two_stage
from hubersed.paths import PATHS

R = PATHS["RESULTS"]
RUNS = {"baseline": "2026-12-13_both_pairs_outlier_list", "ubersed": "2026-12-14_ubersed_mocks"}
sample = np.load(R / "2026-12-12_factorized_outlier_flows" / "sample.npz")["target_id"]

# %% The cut that flags each galaxy in each run
lists = []
for run, folder in RUNS.items():
    flagged = two_stage(np.load(R / folder / "scores.npz"), sample)
    cut = np.repeat(list(flagged), [len(tid) for tid in flagged.values()])
    lists.append(Table({"target_id": np.concatenate(list(flagged.values())), run: cut}))
    print(run, {name: len(tid) for name, tid in flagged.items()}, "of", len(sample))
both = join(*lists, join_type="outer")
print(f"in both runs: {len(join(*lists))}")
both.filled("").write(R / RUNS["ubersed"] / "outliers.tsv", format="ascii.tab", overwrite=True)
