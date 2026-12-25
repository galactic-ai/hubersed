"""How ordinary the baseline outliers look to the UberSED mocks.

QUESTION: do the reduction issues that UberSED does not flag look like its mocks?
INPUTS: scores.npz of the baseline and UberSED flows, sample.npz, classes.ecsv, baseline_tags.tsv,
    review_105.tsv.
COMMAND: ``uv run python experiments/2026-12-23_outlier_analysis/coverage.py``.
RESULT: 247 of the 274 reduction issues are not flagged. Their median p is 0.054, against 0.36 for the
    other baseline outliers that drop out and 0.82 for the rest of the sample.
Assumptions: p is the share of calibration mocks with a higher continuum score. It says whether the
    mocks hold such a spectrum, not whether the model fits it.
Table coverage.ecsv.
"""

import numpy as np
from astropy.table import Table

from hubersed.detect.outlier_flows import two_stage
from hubersed.paths import PATHS

R = PATHS["RESULTS"]
OUT = R / "2026-12-23_outlier_analysis"
RUNS = {"baseline": "2026-12-13_both_pairs_outlier_list", "ubersed": "2026-12-14_ubersed_mocks"}

sample = np.load(R / "2026-12-12_factorized_outlier_flows" / "sample.npz")["target_id"]
tags = [Table.read(OUT / f, format="ascii.tab") for f in ("baseline_tags.tsv", "review_105.tsv")]
issues = np.concatenate([t["target_id"][t["kind"] == "data"] for t in tags])
scores = {name: np.load(R / folder / "scores.npz") for name, folder in RUNS.items()}
flagged = {n: np.concatenate(list(two_stage(s, sample).values())) for n, s in scores.items()}

s = scores["ubersed"]
mock, desi = (sum(s[f"{k}_{c}"].mean(0) for c in ("cont10", "cont15")) for k in ("mock", "desi"))
mock = np.sort(mock[s["mock_part"] == 2])
p = 1 - np.searchsorted(mock, desi) / len(mock)

ids = s["desi_tid"]
outlier, issue = np.isin(ids, flagged["baseline"]), np.isin(ids, issues)
dropped = outlier & ~np.isin(ids, flagged["ubersed"])
groups = {
    "Reduction issues not flagged by UberSED": dropped & issue,
    "Other baseline outliers not flagged by UberSED": dropped & ~issue,
    "Rest of the sample": np.isin(ids, sample) & ~outlier,
}
rows = [(g, k.sum(), np.median(p[k]), 100 * (p[k] < 0.05).mean()) for g, k in groups.items()]
table = Table(rows=rows, names=["group", "n", "median_p", "percent_below_0.05"])
table["median_p"].format, table["percent_below_0.05"].format = ".3f", ".1f"
table.write(OUT / "coverage.ecsv", overwrite=True)
table.pprint_all()
