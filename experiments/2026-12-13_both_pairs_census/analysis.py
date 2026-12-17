"""DR1 coadd spectrum and Legacy DR9 cutout of every outlier, for blind visual tags.

SUPERSEDED: the census tags are redone from 2026-12-17_outlier_cutouts; the code is in the git history.

QUESTION: what do the outliers look like, spectrum and image?
HYPOTHESIS: none registered; a visual look.
INPUTS: rules.tsv here (rules.py), data/datasets/desi_sv3_bright_v1, data/fastspecfit_v4.0,
cutouts cached by earlier galleries.
SEED: none.
COMMAND: ``uv run python experiments/2026-12-13_both_pairs_census/analysis.py``.
RESULT: 2026-12-14. 3,899 figures, as figures.tsv.
FIGURES: results/2026-12-13_both_pairs_census/<NNNN>_<TARGETID>.png, NNNN in TARGETID order.
"""

raise SystemExit("Superseded: see experiments/2026-12-17_outlier_cutouts.")
