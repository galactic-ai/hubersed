"""Blind visual tags of the figures against the rule classes of rules.py.

SUPERSEDED: the census tags are redone from 2026-12-17_outlier_cutouts; the code is in the git history.

Tags come from the figures alone (tag_instructions.txt). Source census: the 2026-11-24 census
class; new: tagged here.
QUESTION: how often does the visual tag agree with the rule class, and which tags fit no class?
HYPOTHESIS: none registered.
INPUTS: visual_tags.tsv here, figures.tsv and rules.tsv of this experiment.
SEED: none.
COMMAND: ``uv run python experiments/2026-12-13_both_pairs_census/compare.py``.
RESULT: 2026-12-14. All 3,899: emission_line 2,468, new 594 (567 a line in a masked gap), bad_data
216, bad_sky 162, quiescent 161, star 155, composite 98, agn 38. Tag differs from the rule class
for 955 of the 3,284 placed new rows.
Assumptions: one blind tagger per figure; taggers split camera-join spikes between bad_data and
bad_sky.
FIGURES: none (compare.txt).
"""

raise SystemExit("Superseded: see experiments/2026-12-17_outlier_cutouts.")
