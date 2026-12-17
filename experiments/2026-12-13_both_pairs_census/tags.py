"""Visual tag of every outlier figure: the 2026-11-24 census class, else the blind tag in tags_raw.

SUPERSEDED: the census tags are redone from 2026-12-17_outlier_cutouts; the code is in the git history.

Figures with neither go to new batch lists of about 66 for the taggers (tag_instructions.txt).
Once none are left, the script writes visual_tags.tsv for compare.py.
INPUTS: figures.tsv (analysis.py), sample.tsv (sample.py) and tags_raw/batch*.tsv.
COMMAND: ``uv run python experiments/2026-12-13_both_pairs_census/tags.py``.
OUTPUT: visual_tags.tsv here (nn, target_id, tag, source, note), or tags_raw/batchNN.list.
RESULT: 2026-12-14. 3,899 tagged: 287 census classes, 3,612 blind tags (1,736 in batches 55-81).
"""

raise SystemExit("Superseded: see experiments/2026-12-17_outlier_cutouts.")
