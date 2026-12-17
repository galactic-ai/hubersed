"""Census classes from the measured columns, checked on the 287 outliers the census already sorted.

SUPERSEDED: the census tags are redone from 2026-12-17_outlier_cutouts; the code is in the git history.

Rules apply in order, first match wins. Each comes from the 2026-11-24 collect.txt cross-checks:
screen fibre -> fibre (6 of 6 fibre), screen star -> star (16 of 17), FastSpecFit AGN -> agn (23 of
29), BPT composite and WHAN AGN-like -> composite (5 of 5), FastSpecFit emission line ->
emission_line (220 of 221). FastSpecFit no strong lines stays unplaced: quiescent, bad_sky and
bad_data share it and no column separates them. No QAFIBERSTATUS rule: a set bit is no more common
in bad_data than in emission_line (rules.txt).
QUESTION: which census class does each outlier fall in by the measured columns?
HYPOTHESIS: none registered.
INPUTS: census.tsv here (seed.py).
SEED: none.
COMMAND: ``uv run python experiments/2026-12-13_both_pairs_census/rules.py``.
RESULT: 2026-12-13. Agreement on the 287: emission_line 218/220, star 16/17, fibre 6/6,
composite 3/3, agn 3/9, bad_data 0/15, bad_sky 0/13, quiescent 0/3, transient 0/1. All 3,899:
emission_line 3,285, unplaced 345, star 132, composite 76, agn 44, fibre 17.
Assumptions: rules set on the 310 census outliers, so the 287 check is in-sample; FastSpecFit v4.0.
FIGURES: none (rules.tsv and rules.txt).
"""

raise SystemExit("Superseded: see experiments/2026-12-17_outlier_cutouts.")
